"""Section-aware document chunker for technical specifications, papers, and docs."""

from __future__ import annotations

import re
from dataclasses import dataclass

ACRONYM_RE = re.compile(r"\b[A-Z]{2,}(?:-[A-Z0-9]+)?\b")
MD_HEADING_RE = re.compile(r"^(#{1,4})\s+(.+?)\s*#*$")
RST_UNDERLINE_RE = re.compile(r"^([=\-~^\"`#*+])\1{2,}\s*$")
NUMBERED_HEADING_RE = re.compile(
    r"^(?:(?:section|chapter|appendix)\s+)?(\d+(?:\.\d+){0,3}|[A-Z]\.\d+(?:\.\d+)?)\.?\s+([A-Z][^\n]{2,95})$"
)
UPPERCASE_HEADING_RE = re.compile(r"^[A-Z][A-Z0-9\s/\-:&()]{3,70}$")

STANDARD_HEADINGS = {
    "abstract",
    "introduction",
    "overview",
    "background",
    "motivation",
    "purpose",
    "scope",
    "architecture",
    "system overview",
    "system architecture",
    "design",
    "methodology",
    "methods",
    "implementation",
    "evaluation",
    "results",
    "discussion",
    "security considerations",
    "iana considerations",
    "conclusions",
    "conclusion",
    "related work",
    "future work",
    "summary",
    "glossary",
    "acronyms",
    "terminology",
    "requirements",
    "interface requirements",
    "references",
    "bibliography",
    "acknowledgements",
    "acknowledgments",
    "normative references",
    "informative references",
}

TRAILING_NOISE_HEADINGS = {
    "references",
    "bibliography",
    "normative references",
    "informative references",
    "acknowledgements",
    "acknowledgments",
    "works cited",
    "table of contents",
    "contents",
}


@dataclass
class SectionChunk:
    """A clean, section-aligned chunk ready for analysis, labeling, or LLM input."""

    chunk_id: str
    doc_id: str
    source: str
    category: str
    doc_title: str
    url: str
    file_type: str
    section_index: int
    section_heading: str
    word_count: int
    char_count: int
    alpha_ratio: float
    acronym_count: int
    acronym_density: float
    fk_grade: float | None
    text: str


def _is_heading_line(line: str, file_type: str) -> str | None:
    """Return cleaned heading text if a line looks like a section heading, else None."""
    stripped = line.strip()
    if not stripped or len(stripped) > 110:
        return None

    # Markdown headings
    md_match = MD_HEADING_RE.match(stripped)
    if md_match:
        return md_match.group(2).strip()

    # Reject lines that look like normal prose sentences ending in periods or commas
    if stripped.endswith((".", ",", ";", ":")) and not stripped.lower().rstrip(":") in STANDARD_HEADINGS:
        return None

    # Numbered technical / RFC / PDF headings (e.g., "2.1 Interface Overview")
    num_match = NUMBERED_HEADING_RE.match(stripped)
    if num_match:
        heading_body = num_match.group(2).strip()
        # Avoid false positives on numbered list items or citations
        if len(heading_body.split()) <= 12 and not heading_body.endswith("."):
            return stripped

    # Standard section titles (case-insensitive)
    normalized = stripped.lower().rstrip(":")
    if normalized in STANDARD_HEADINGS:
        return stripped.rstrip(":")

    # Short ALL-CAPS headings in PDFs/RFCs (e.g., "SYSTEM ARCHITECTURE")
    if file_type in ("pdf", "txt") and UPPERCASE_HEADING_RE.match(stripped):
        words = stripped.split()
        alpha_chars = sum(1 for c in stripped if c.isalpha())
        if 1 <= len(words) <= 8 and alpha_chars >= 4:
            return stripped.title()

    return None


def _is_noise_heading(heading: str) -> bool:
    """Check if a section heading is a bibliography, TOC, or acknowledgements block."""
    # Strip leading section numbers like "7. References" -> "references"
    cleaned = re.sub(r"^(?:appendix\s+)?[\dA-Z]+(?:\.\d+)*\.?\s+", "", heading, flags=re.IGNORECASE)
    cleaned = cleaned.strip().lower().rstrip(":")
    return cleaned in TRAILING_NOISE_HEADINGS


def split_into_raw_sections(
    text: str,
    *,
    file_type: str = "pdf",
    strip_references: bool = True,
) -> list[tuple[str, str]]:
    """Split cleaned document text into (section_heading, section_body) pairs."""
    lines = text.splitlines()
    sections: list[tuple[str, list[str]]] = []
    current_heading = "Introduction / Preamble"
    current_lines: list[str] = []

    i = 0
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        # Check reStructuredText underlined heading (current line + next line underline)
        if (
            file_type == "rst"
            and stripped
            and i + 1 < len(lines)
            and RST_UNDERLINE_RE.match(lines[i + 1].strip())
            and len(lines[i + 1].strip()) >= min(len(stripped), 3)
        ):
            if current_lines:
                sections.append((current_heading, current_lines))
            current_heading = stripped
            current_lines = []
            i += 2
            continue

        heading = _is_heading_line(line, file_type)
        if heading is not None:
            if current_lines:
                sections.append((current_heading, current_lines))
            current_heading = heading
            current_lines = []
            i += 1
            continue

        current_lines.append(line)
        i += 1

    if current_lines:
        sections.append((current_heading, current_lines))

    result: list[tuple[str, str]] = []
    for heading, body_lines in sections:
        if strip_references and _is_noise_heading(heading):
            continue
        body = "\n".join(body_lines).strip()
        if body:
            result.append((heading, body))
    return result


def _split_long_section(heading: str, body: str, max_words: int) -> list[tuple[str, str]]:
    """Split an oversized section along paragraph boundaries into balanced parts."""
    words = body.split()
    if len(words) <= max_words:
        return [(heading, body)]

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", body) if p.strip()]
    parts: list[str] = []
    buf: list[str] = []
    buf_words = 0

    for para in paragraphs:
        p_words = para.split()
        # Handle a single huge paragraph by slicing into word windows
        if len(p_words) > max_words:
            if buf:
                parts.append("\n\n".join(buf))
                buf, buf_words = [], 0
            for start in range(0, len(p_words), max_words):
                parts.append(" ".join(p_words[start : start + max_words]))
            continue

        if buf and buf_words + len(p_words) > max_words:
            parts.append("\n\n".join(buf))
            buf = [para]
            buf_words = len(p_words)
        else:
            buf.append(para)
            buf_words += len(p_words)

    if buf:
        parts.append("\n\n".join(buf))

    if len(parts) == 1:
        return [(heading, parts[0])]
    return [(f"{heading} (Part {idx})", part) for idx, part in enumerate(parts, start=1)]


def _merge_small_sections(
    sections: list[tuple[str, str]],
    *,
    min_words: int,
    max_words: int,
) -> list[tuple[str, str]]:
    """Merge very short consecutive sections so chunks stay meaningful."""
    if not sections:
        return []

    merged: list[tuple[str, str]] = []
    pending_heading: str | None = None
    pending_body: str = ""

    for heading, body in sections:
        if pending_heading is None:
            pending_heading, pending_body = heading, body
            continue

        pending_wc = len(pending_body.split())
        body_wc = len(body.split())
        if pending_wc < min_words and pending_wc + body_wc <= max_words:
            combined_heading = (
                pending_heading
                if pending_heading == heading
                else f"{pending_heading} / {heading}"
            )
            pending_heading = combined_heading[:120]
            pending_body = f"{pending_body}\n\n{heading}\n{body}"
        else:
            merged.append((pending_heading, pending_body))
            pending_heading, pending_body = heading, body

    if pending_heading is not None:
        merged.append((pending_heading, pending_body))
    return merged


SENTENCE_SPLIT_RE = re.compile(r"[.!?]+(?:\s+|$)")
WORD_RE = re.compile(r"[A-Za-z]+")
VOWEL_GROUP_RE = re.compile(r"[aeiouy]+", re.IGNORECASE)


def _count_syllables(word: str) -> int:
    """Estimate English syllable count without external dictionary downloads."""
    w = word.lower()
    if len(w) <= 3:
        return 1
    if w.endswith("e") and not w.endswith(("le", "ye")):
        w = w[:-1]
    groups = VOWEL_GROUP_RE.findall(w)
    return max(1, len(groups))


def _compute_fk_grade(text: str) -> float | None:
    """Compute Flesch-Kincaid Grade Level cleanly and offline (no NLTK downloads)."""
    words = WORD_RE.findall(text)
    if not words:
        return None
    sentences = [s for s in SENTENCE_SPLIT_RE.split(text) if WORD_RE.search(s)]
    num_sentences = max(1, len(sentences))
    num_words = len(words)
    num_syllables = sum(_count_syllables(w) for w in words)
    grade = 0.39 * (num_words / num_sentences) + 11.8 * (num_syllables / num_words) - 15.59
    return round(grade, 2)


def chunk_document(
    *,
    doc_id: str,
    text: str,
    source: str,
    category: str,
    doc_title: str,
    url: str,
    file_type: str = "pdf",
    min_chunk_words: int = 30,
    max_chunk_words: int | None = None,
    merge_small_sections: bool = False,
    strip_references: bool = True,
) -> list[SectionChunk]:
    """Split a cleaned document into section-based chunks (one chunk per section by default).

    When `merge_small_sections=False` and `max_chunk_words=None` (default), every detected
    section becomes its own chunk containing all text up to the next section heading.
    """
    raw_sections = split_into_raw_sections(
        text,
        file_type=file_type,
        strip_references=strip_references,
    )
    if not raw_sections and text.strip():
        raw_sections = [("Document Body", text.strip())]

    if merge_small_sections:
        sections = _merge_small_sections(
            raw_sections,
            min_words=min_chunk_words,
            max_words=max_chunk_words or 100000,
        )
    else:
        sections = raw_sections

    if max_chunk_words is not None:
        sized: list[tuple[str, str]] = []
        for heading, body in sections:
            sized.extend(_split_long_section(heading, body, max_words=max_chunk_words))
    else:
        sized = sections

    chunks: list[SectionChunk] = []
    for idx, (heading, body) in enumerate(sized, start=1):
        words = body.split()
        wc = len(words)
        non_space = [ch for ch in body if not ch.isspace()]
        alpha_ratio = (
            sum(1 for ch in non_space if ch.isalpha()) / len(non_space) if non_space else 0.0
        )
        acronyms = ACRONYM_RE.findall(body)
        acronym_density = len(acronyms) / wc if wc else 0.0

        chunks.append(
            SectionChunk(
                chunk_id=f"{doc_id}__sec{idx:03d}",
                doc_id=doc_id,
                source=source,
                category=category,
                doc_title=doc_title,
                url=url,
                file_type=file_type,
                section_index=idx,
                section_heading=heading,
                word_count=wc,
                char_count=len(body),
                alpha_ratio=round(alpha_ratio, 3),
                acronym_count=len(acronyms),
                acronym_density=round(acronym_density, 4),
                fk_grade=_compute_fk_grade(body),
                text=body,
            )
        )
    return chunks
