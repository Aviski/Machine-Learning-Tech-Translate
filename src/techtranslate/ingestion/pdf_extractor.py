"""PDF and technical document text extraction utilities."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass
class ExtractedDocument:
    """Structured text extracted from a raw technical document."""

    doc_id: str
    source_path: str
    num_pages: int
    text: str
    chars_per_page: float


def extract_pdf(pdf_path: Path, doc_id: str | None = None) -> ExtractedDocument:
    """Extract plain text from a native-text PDF using PyMuPDF (fitz)."""
    import fitz  # PyMuPDF

    pages: list[str] = []
    with fitz.open(pdf_path) as doc:
        for page in doc:
            pages.append(page.get_text("text"))

    full_text = "\n\n".join(pages)
    num_pages = max(len(pages), 1)
    return ExtractedDocument(
        doc_id=doc_id or pdf_path.stem,
        source_path=str(pdf_path),
        num_pages=len(pages),
        text=full_text,
        chars_per_page=len(full_text) / num_pages,
    )
