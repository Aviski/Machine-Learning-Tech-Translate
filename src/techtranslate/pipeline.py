"""End-to-end ingestion, ML complexity scoring, and batched dynamic LLM translation pipeline."""

from __future__ import annotations

import re
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from techtranslate.features.complexity_features import extract_basic_features
from techtranslate.ingestion.pdf_extractor import extract_pdf_paragraphs
from techtranslate.models.predict import map_score_to_level, predict_from_vector
from techtranslate.rewriter.guided_rewriter import (
    build_batch_guided_prompt,
    build_guided_prompt,
    extract_detected_jargon,
)
from techtranslate.rewriter.llm_client import OpenAICompatibleLLMClient

IngestMode = Literal["split", "single"]
OutputFormat = Literal["paragraphs", "outline"]

_MARKER_RE = re.compile(r"(?m)^\s*\[P(\d+)\]\s*")


@dataclass
class _ScoredUnit:
    index: int
    text: str
    label: str
    complexity_score: float
    simplification_level: str
    probabilities: dict[str, float]
    detected_jargon: list[str]
    word_count: int
    flesch_kincaid_grade: float


@dataclass
class TranslatedParagraph:
    """Scored and translated output for a single paragraph or unified document."""

    index: int
    original_text: str
    translated_text: str
    label: str
    complexity_score: float
    simplification_level: str
    probabilities: dict[str, float]
    detected_jargon: list[str]
    word_count: int
    flesch_kincaid_grade: float
    prompt_preview: str | None = None


@dataclass
class TranslationOutput:
    """Complete result returned by the translation pipeline."""

    title: str
    source_type: Literal["text", "pdf"]
    mode: IngestMode
    audience_key: str
    audience_label: str
    output_format: OutputFormat
    overall_label: str
    overall_score: float
    overall_simplification_level: str
    model_used: str
    dry_run: bool
    llm_calls_made: int
    paragraphs: list[TranslatedParagraph]
    pdf_stats: dict[str, Any] | None = field(default=None)


def _subdivide_long_block(block: str, max_words: int = 350) -> list[str]:
    """Subdivide an overly long paragraph along sentence boundaries."""
    words = block.split()
    if len(words) <= max_words:
        return [block]

    sentences = re.split(r"(?<=[.!?])\s+", block)
    parts: list[str] = []
    buf: list[str] = []
    buf_words = 0
    for sent in sentences:
        sw = len(sent.split())
        if buf and buf_words + sw > max_words:
            parts.append(" ".join(buf))
            buf = [sent]
            buf_words = sw
        else:
            buf.append(sent)
            buf_words += sw
    if buf:
        parts.append(" ".join(buf))
    return parts


def _split_paragraphs(text: str, *, max_words_per_unit: int = 350) -> list[str]:
    """Split text on blank lines; subdivide overly long blocks along sentences."""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not normalized:
        return []

    raw_blocks = [b.strip() for b in re.split(r"\n\s*\n+", normalized) if b.strip()]
    units: list[str] = []
    for block in raw_blocks:
        units.extend(_subdivide_long_block(block, max_words=max_words_per_unit))
    return units


def ingest_text(text: str, mode: IngestMode = "split") -> list[str]:
    """Ingest pasted text as either separate paragraphs or a single unified block."""
    cleaned = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not cleaned:
        return []
    if mode == "single":
        collapsed = re.sub(r"\n{3,}", "\n\n", cleaned)
        return [collapsed]
    return _split_paragraphs(cleaned)


def ingest_pdf_bytes(
    pdf_bytes: bytes,
    filename: str = "uploaded.pdf",
    mode: IngestMode = "split",
) -> tuple[list[str], dict[str, Any]]:
    """Extract layout-aware paragraphs from uploaded PDF bytes + extraction metadata."""
    suffix = Path(filename).suffix or ".pdf"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=True) as tmp:
        tmp.write(pdf_bytes)
        tmp.flush()
        paragraphs, extracted = extract_pdf_paragraphs(Path(tmp.name), doc_id=Path(filename).stem)

        if not paragraphs:
            # Relax page filters for very short PDFs (e.g., 1-paragraph PDFs)
            paragraphs, extracted = extract_pdf_paragraphs(
                Path(tmp.name),
                doc_id=Path(filename).stem,
                min_chars_per_page=10,
                min_page_alpha_ratio=0.2,
            )

    pdf_stats = {
        "num_pages": extracted.num_pages,
        "pages_kept": extracted.pages_kept,
        "pages_dropped_scanned": extracted.pages_dropped_scanned,
        "pages_dropped_low_alpha": extracted.pages_dropped_low_alpha,
        "chars_per_page": round(extracted.chars_per_page, 1),
    }

    if not paragraphs:
        return [], pdf_stats

    if mode == "single":
        return ["\n\n".join(paragraphs)], pdf_stats

    units: list[str] = []
    for para in paragraphs:
        units.extend(_subdivide_long_block(para, max_words=350))
    return units, pdf_stats


def _score_to_overall_label(score: float) -> str:
    if score < 0.35:
        return "LOW"
    if score < 0.70:
        return "MED"
    return "HIGH"


def _group_into_batches(
    scored: list[_ScoredUnit],
    *,
    max_batch_words: int = 1500,
) -> list[list[_ScoredUnit]]:
    """Pack consecutive scored paragraphs into ~max_batch_words batches."""
    batches: list[list[_ScoredUnit]] = []
    current: list[_ScoredUnit] = []
    current_words = 0

    for item in scored:
        if current and current_words + item.word_count > max_batch_words:
            batches.append(current)
            current = [item]
            current_words = item.word_count
        else:
            current.append(item)
            current_words += item.word_count

    if current:
        batches.append(current)
    return batches


def _parse_batch_response(response_text: str, expected_indices: list[int]) -> dict[int, str]:
    """Parse `[P1] ... [P2] ...` sections from an LLM batch response."""
    matches = list(_MARKER_RE.finditer(response_text))
    if not matches:
        # Fallback: split by blank lines if counts align, otherwise attach whole response to first
        blocks = [b.strip() for b in re.split(r"\n\s*\n+", response_text.strip()) if b.strip()]
        if len(blocks) == len(expected_indices):
            return dict(zip(expected_indices, blocks, strict=True))
        return {expected_indices[0]: response_text.strip()}

    parsed: dict[int, str] = {}
    for pos, match in enumerate(matches):
        idx = int(match.group(1))
        start = match.end()
        end = matches[pos + 1].start() if pos + 1 < len(matches) else len(response_text)
        parsed[idx] = response_text[start:end].strip()
    return parsed


def _format_annotated_batch(batch: list[_ScoredUnit]) -> str:
    blocks: list[str] = []
    for item in batch:
        jargon_str = ", ".join(item.detected_jargon) if item.detected_jargon else "None"
        header = (
            f"[P{item.index} | Complexity: {item.label} ({item.complexity_score:.2f}) "
            f"| Simplification: {item.simplification_level} | Jargon: {jargon_str}]"
        )
        blocks.append(f"{header}\n{item.text}")
    return "\n\n".join(blocks)


async def translate_units(
    units: list[str],
    *,
    title: str,
    source_type: Literal["text", "pdf"],
    mode: IngestMode,
    bundle: dict[str, Any],
    audience_key: str,
    audience_cfg: dict[str, Any],
    output_format: OutputFormat,
    template_path: Path,
    batch_template_path: Path | None = None,
    llm_client: OpenAICompatibleLLMClient,
    model_name: str | None = None,
    dry_run: bool = False,
    pdf_stats: dict[str, Any] | None = None,
    max_batch_words: int = 1500,
) -> TranslationOutput:
    """Score every unit locally with the ML model, then translate in context-preserving batches."""
    effective_model = (model_name or llm_client.settings.default_model).strip()
    audience_label = str(audience_cfg["label"])
    audience_focus = str(audience_cfg["focus"])
    target_grade_level = int(audience_cfg["target_grade_level"])

    # 1. Score every paragraph locally using the trained ordinal ML model
    scored_units: list[_ScoredUnit] = []
    for idx, unit_text in enumerate(units, start=1):
        feats = extract_basic_features(unit_text)
        pred = predict_from_vector(feats.to_vector(), bundle)
        jargon = extract_detected_jargon(unit_text)
        scored_units.append(
            _ScoredUnit(
                index=idx,
                text=unit_text,
                label=pred.label,
                complexity_score=round(pred.complexity_score, 4),
                simplification_level=pred.simplification_level,
                probabilities={k: round(v, 4) for k, v in pred.normalized_probabilities.items()},
                detected_jargon=jargon,
                word_count=feats.word_count,
                flesch_kincaid_grade=round(feats.flesch_kincaid_grade, 2),
            )
        )

    # 2. Group into ~1,500-word batches and translate with rolling context
    batches = _group_into_batches(scored_units, max_batch_words=max_batch_words)
    results: list[TranslatedParagraph] = []
    llm_calls_made = 0
    preceding_context: str | None = None

    for batch in batches:
        use_batch_prompt = (
            len(batch) > 1
            and output_format == "paragraphs"
            and batch_template_path is not None
            and batch_template_path.exists()
        )

        if use_batch_prompt:
            annotated = _format_annotated_batch(batch)
            prompt = build_batch_guided_prompt(
                annotated_paragraphs=annotated,
                audience_label=audience_label,
                audience_focus=audience_focus,
                target_grade_level=target_grade_level,
                template_path=batch_template_path,
                preceding_context=preceding_context,
            )

            if dry_run:
                translated_map = {
                    item.index: (
                        f"[Dry-Run Preview — {item.label} complexity ({item.complexity_score:.2f}), "
                        f"{item.simplification_level} simplification for {audience_label}]\n\n"
                        f"{item.text}"
                    )
                    for item in batch
                }
            else:
                raw_response = await llm_client.complete(prompt, model_name=effective_model)
                llm_calls_made += 1
                translated_map = _parse_batch_response(
                    raw_response, [item.index for item in batch]
                )

            for pos, item in enumerate(batch):
                translated_text = translated_map.get(item.index, "").strip()
                if not translated_text:
                    translated_text = item.text
                results.append(
                    TranslatedParagraph(
                        index=item.index,
                        original_text=item.text,
                        translated_text=translated_text,
                        label=item.label,
                        complexity_score=item.complexity_score,
                        simplification_level=item.simplification_level,
                        probabilities=item.probabilities,
                        detected_jargon=item.detected_jargon,
                        word_count=item.word_count,
                        flesch_kincaid_grade=item.flesch_kincaid_grade,
                        prompt_preview=prompt if (dry_run and pos == 0) else None,
                    )
                )
        else:
            # Single paragraph or outline mode
            for item in batch:
                prompt = build_guided_prompt(
                    document_text=item.text,
                    audience_label=audience_label,
                    audience_focus=audience_focus,
                    complexity_label=item.label,
                    complexity_score=item.complexity_score,
                    simplification_level=item.simplification_level,
                    target_grade_level=target_grade_level,
                    detected_jargon=item.detected_jargon,
                    template_path=template_path,
                )
                if dry_run:
                    translated_text = (
                        f"[Dry-Run Preview — {item.label} complexity ({item.complexity_score:.2f}), "
                        f"{item.simplification_level} simplification for {audience_label}]\n\n"
                        f"{item.text}"
                    )
                else:
                    translated_text = await llm_client.complete(prompt, model_name=effective_model)
                    llm_calls_made += 1

                results.append(
                    TranslatedParagraph(
                        index=item.index,
                        original_text=item.text,
                        translated_text=translated_text,
                        label=item.label,
                        complexity_score=item.complexity_score,
                        simplification_level=item.simplification_level,
                        probabilities=item.probabilities,
                        detected_jargon=item.detected_jargon,
                        word_count=item.word_count,
                        flesch_kincaid_grade=item.flesch_kincaid_grade,
                        prompt_preview=prompt if dry_run else None,
                    )
                )

        # Carry the last paragraph of this batch as read-only context for the next batch
        preceding_context = batch[-1].text[:1000]

    if results:
        overall_score = round(sum(r.complexity_score for r in results) / len(results), 4)
        overall_label = (
            results[0].label if len(results) == 1 else _score_to_overall_label(overall_score)
        )
    else:
        overall_score = 0.0
        overall_label = "LOW"

    return TranslationOutput(
        title=title,
        source_type=source_type,
        mode=mode,
        audience_key=audience_key,
        audience_label=audience_label,
        output_format=output_format,
        overall_label=overall_label,
        overall_score=overall_score,
        overall_simplification_level=map_score_to_level(overall_score),
        model_used=effective_model,
        dry_run=dry_run,
        llm_calls_made=llm_calls_made,
        paragraphs=results,
        pdf_stats=pdf_stats,
    )
