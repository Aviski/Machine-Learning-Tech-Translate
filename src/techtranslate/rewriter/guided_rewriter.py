"""Complexity-guided LLM prompt builder and jargon extractor."""

from __future__ import annotations

import re
from pathlib import Path

from techtranslate.features.complexity_features import ACRONYM_PATTERN

_ALPHA_WORD_RE = re.compile(r"\b[A-Za-z][A-Za-z0-9_-]{3,}\b")


def extract_detected_jargon(
    text: str,
    *,
    rare_zipf_threshold: float = 3.2,
    max_terms: int = 12,
) -> list[str]:
    """Extract unique acronyms and rare technical terms to define inline."""
    seen: set[str] = set()
    terms: list[str] = []

    for match in ACRONYM_PATTERN.findall(text):
        key = match.upper()
        if key not in seen:
            seen.add(key)
            terms.append(match)
            if len(terms) >= max_terms:
                return terms

    try:
        from wordfreq import zipf_frequency
    except ImportError:
        return terms

    candidates: list[tuple[float, str]] = []
    for word in _ALPHA_WORD_RE.findall(text):
        lower = word.lower()
        if lower in seen or word.upper() in seen:
            continue
        if any(ch.isdigit() for ch in word):
            continue
        z = float(zipf_frequency(lower, "en"))
        if 0.0 < z < rare_zipf_threshold:
            seen.add(lower)
            candidates.append((z, word))

    candidates.sort(key=lambda item: item[0])
    for _, word in candidates:
        terms.append(word)
        if len(terms) >= max_terms:
            break

    return terms


def build_guided_prompt(
    *,
    document_text: str,
    audience_label: str,
    audience_focus: str,
    complexity_score: float,
    simplification_level: str,
    target_grade_level: int,
    detected_jargon: list[str],
    template_path: Path,
    complexity_label: str = "MED",
) -> str:
    """Populate a complexity-guided prompt template."""
    template = template_path.read_text(encoding="utf-8")
    jargon_str = ", ".join(detected_jargon) if detected_jargon else "None detected"
    return template.format(
        document_text=document_text,
        audience_label=audience_label,
        audience_focus=audience_focus,
        complexity_label=complexity_label,
        complexity_score=complexity_score,
        simplification_level=simplification_level,
        target_grade_level=target_grade_level,
        detected_jargon=jargon_str,
    )


def build_batch_guided_prompt(
    *,
    annotated_paragraphs: str,
    audience_label: str,
    audience_focus: str,
    target_grade_level: int,
    template_path: Path,
    preceding_context: str | None = None,
) -> str:
    """Populate the batched annotated-paragraph prompt template with optional rolling context."""
    template = template_path.read_text(encoding="utf-8")
    if preceding_context and preceding_context.strip():
        context_section = (
            "\nPreceding Context (for continuity only — do NOT rewrite this section):\n"
            f"{preceding_context.strip()}\n"
        )
    else:
        context_section = ""
    return template.format(
        audience_label=audience_label,
        audience_focus=audience_focus,
        target_grade_level=target_grade_level,
        context_section=context_section,
        annotated_paragraphs=annotated_paragraphs,
    )
