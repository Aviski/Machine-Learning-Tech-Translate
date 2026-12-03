"""PDF and technical document text extraction and cleaning utilities.

Uses PyMuPDF (`pymupdf`) for PDFs and implements Section 4 of docs/data_acquisition.md:
- Per-page extractability check (>= 100 chars/page to skip scanned/blank pages)
- Per-page alpha-character ratio check (>= 0.65 to skip hex dumps & numeric tables)
- Repeated header/footer, page-number, and TOC dot-leader stripping
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

PAGE_NUMBER_RE = re.compile(
    r"^\s*(?:page\s+\d+(?:\s+of\s+\d+)?|[-–—]?\s*\d+\s*[-–—]?|\[\s*page\s+\d+\s*\])\s*$",
    re.IGNORECASE,
)
RFC_PAGE_FOOTER_RE = re.compile(r"^.*\[Page\s+\d+\]\s*$", re.IGNORECASE)
RFC_PAGE_HEADER_RE = re.compile(r"^\s*RFC\s+\d+\s+.*\d{4}\s*$")
HYPHEN_LINEBREAK_RE = re.compile(r"([A-Za-z])-\n([a-z])")
YAML_FRONTMATTER_RE = re.compile(r"\A---\s*\n.*?\n---\s*\n", re.DOTALL)
TOC_DOT_LEADER_RE = re.compile(r"^.{3,100}\.{4,}\s*\d+\s*$")


@dataclass
class ExtractedDocument:
    """Structured text extracted from a raw technical document."""

    doc_id: str
    source_path: str
    file_type: str
    num_pages: int
    pages_kept: int
    pages_dropped_scanned: int
    pages_dropped_low_alpha: int
    text: str
    chars_per_page: float


def _page_alpha_ratio(text: str) -> float:
    non_space = [ch for ch in text if not ch.isspace()]
    if not non_space:
        return 0.0
    return sum(1 for ch in non_space if ch.isalpha()) / len(non_space)


def _strip_repeated_headers_footers(pages: list[str]) -> list[str]:
    """Remove lines that repeat at the top or bottom of >= 40% of pages."""
    if len(pages) < 4:
        return pages

    top_counts: Counter[str] = Counter()
    bottom_counts: Counter[str] = Counter()
    split_pages: list[list[str]] = []

    for page in pages:
        lines = [ln.strip() for ln in page.splitlines()]
        non_empty = [ln for ln in lines if ln]
        split_pages.append(lines)
        if non_empty:
            top_counts[non_empty[0]] += 1
            bottom_counts[non_empty[-1]] += 1

    threshold = max(3, int(len(pages) * 0.4))
    repeated_top = {ln for ln, c in top_counts.items() if c >= threshold and len(ln) <= 120}
    repeated_bottom = {ln for ln, c in bottom_counts.items() if c >= threshold and len(ln) <= 120}

    cleaned_pages: list[str] = []
    for lines in split_pages:
        filtered: list[str] = []
        non_empty_indices = [i for i, ln in enumerate(lines) if ln]
        first_idx = non_empty_indices[0] if non_empty_indices else -1
        last_idx = non_empty_indices[-1] if non_empty_indices else -1
        for idx, ln in enumerate(lines):
            if idx == first_idx and ln in repeated_top:
                continue
            if idx == last_idx and ln in repeated_bottom:
                continue
            if PAGE_NUMBER_RE.match(ln) or TOC_DOT_LEADER_RE.match(ln):
                continue
            filtered.append(ln)
        cleaned_pages.append("\n".join(filtered))
    return cleaned_pages


def clean_extracted_text(text: str, *, file_type: str = "pdf") -> str:
    """Normalize line breaks, strip boilerplate artifacts, and collapse blank lines."""
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x0c", "\n")

    if file_type == "md":
        text = YAML_FRONTMATTER_RE.sub("", text)

    lines: list[str] = []
    for raw_line in text.splitlines():
        line = raw_line.rstrip()
        if file_type == "txt":
            if RFC_PAGE_FOOTER_RE.match(line) or RFC_PAGE_HEADER_RE.match(line):
                continue
        if PAGE_NUMBER_RE.match(line) or TOC_DOT_LEADER_RE.match(line):
            continue
        lines.append(line)

    cleaned = "\n".join(lines)
    if file_type == "pdf":
        cleaned = HYPHEN_LINEBREAK_RE.sub(r"\1\2", cleaned)

    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def filter_pages(
    pages: list[str],
    *,
    min_chars_per_page: int = 100,
    min_page_alpha_ratio: float = 0.65,
) -> tuple[list[str], int, int]:
    """Drop scanned/blank pages (<100 chars) and noisy/numeric pages (alpha < 0.65)."""
    kept: list[str] = []
    dropped_scanned = 0
    dropped_low_alpha = 0

    for page in pages:
        stripped = page.strip()
        if len(stripped) < min_chars_per_page:
            dropped_scanned += 1
            continue
        if _page_alpha_ratio(stripped) < min_page_alpha_ratio:
            dropped_low_alpha += 1
            continue
        kept.append(page)

    return kept, dropped_scanned, dropped_low_alpha


def extract_pdf(
    pdf_path: Path,
    doc_id: str | None = None,
    *,
    min_chars_per_page: int = 100,
    min_page_alpha_ratio: float = 0.65,
) -> ExtractedDocument:
    """Extract and clean plain text from a native-text PDF using PyMuPDF."""
    try:
        import pymupdf
    except ImportError:
        import fitz as pymupdf  # type: ignore[no-redef]

    raw_pages: list[str] = []
    with pymupdf.open(pdf_path) as doc:
        for page in doc:
            raw_pages.append(page.get_text("text"))

    num_pages = len(raw_pages)
    raw_total_chars = sum(len(p.strip()) for p in raw_pages)
    chars_per_page = raw_total_chars / max(num_pages, 1)

    deduped_pages = _strip_repeated_headers_footers(raw_pages)
    kept_pages, dropped_scanned, dropped_low_alpha = filter_pages(
        deduped_pages,
        min_chars_per_page=min_chars_per_page,
        min_page_alpha_ratio=min_page_alpha_ratio,
    )
    full_text = clean_extracted_text("\n\n".join(kept_pages), file_type="pdf")

    return ExtractedDocument(
        doc_id=doc_id or pdf_path.stem,
        source_path=str(pdf_path),
        file_type="pdf",
        num_pages=num_pages,
        pages_kept=len(kept_pages),
        pages_dropped_scanned=dropped_scanned,
        pages_dropped_low_alpha=dropped_low_alpha,
        text=full_text,
        chars_per_page=chars_per_page,
    )


def extract_document(
    file_path: Path,
    doc_id: str | None = None,
    *,
    min_chars_per_page: int = 100,
    min_page_alpha_ratio: float = 0.65,
) -> ExtractedDocument:
    """Extract cleaned text from a PDF, TXT, Markdown, or reStructuredText file."""
    ext = file_path.suffix.lower().lstrip(".")
    if ext == "pdf":
        return extract_pdf(
            file_path,
            doc_id=doc_id,
            min_chars_per_page=min_chars_per_page,
            min_page_alpha_ratio=min_page_alpha_ratio,
        )

    raw_text = file_path.read_text(encoding="utf-8", errors="replace")
    cleaned = clean_extracted_text(raw_text, file_type=ext)
    approx_pages = max(1, (len(cleaned) + 2999) // 3000)
    return ExtractedDocument(
        doc_id=doc_id or file_path.stem,
        source_path=str(file_path),
        file_type=ext or "txt",
        num_pages=approx_pages,
        pages_kept=approx_pages,
        pages_dropped_scanned=0,
        pages_dropped_low_alpha=0,
        text=cleaned,
        chars_per_page=len(cleaned) / approx_pages,
    )
