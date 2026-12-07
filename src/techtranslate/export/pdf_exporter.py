"""Generate clean, paginated PDFs from translated output using PyMuPDF Story."""

from __future__ import annotations

import html
from dataclasses import dataclass

import pymupdf


@dataclass
class ExportParagraph:
    """Single translated paragraph entry for PDF export."""

    index: int
    translated_text: str
    label: str | None = None
    complexity_score: float | None = None


_BADGE_STYLES: dict[str, tuple[str, str]] = {
    "LOW": ("#065f46", "#d1fae5"),
    "MED": ("#92400e", "#fef3c7"),
    "HIGH": ("#9f1239", "#ffe4e6"),
}

_PDF_CSS = """
body {
    font-family: sans-serif;
    font-size: 10.5pt;
    line-height: 1.5;
    color: #1e293b;
}
h1 {
    font-size: 18pt;
    color: #0f172a;
    margin: 0 0 6pt 0;
}
.meta {
    font-size: 9.5pt;
    color: #475569;
    margin: 0 0 14pt 0;
    padding-bottom: 10pt;
    border-bottom: 1pt solid #cbd5e1;
}
.para-block {
    margin: 0 0 12pt 0;
}
.para-header {
    font-size: 8.5pt;
    font-weight: bold;
    color: #475569;
    margin: 0 0 3pt 0;
}
.badge {
    font-size: 8pt;
    font-weight: bold;
    padding: 1pt 5pt;
}
p {
    margin: 0 0 7pt 0;
}
"""


def _render_text_as_html_paragraphs(text: str) -> str:
    blocks = [b.strip() for b in text.replace("\r\n", "\n").split("\n\n") if b.strip()]
    if not blocks:
        return "<p></p>"
    rendered: list[str] = []
    for block in blocks:
        escaped = html.escape(block).replace("\n", "<br/>")
        rendered.append(f"<p>{escaped}</p>")
    return "".join(rendered)


def export_translation_to_pdf(
    *,
    title: str,
    audience_label: str,
    overall_label: str,
    overall_score: float,
    paragraphs: list[ExportParagraph],
    include_complexity_badges: bool = True,
) -> bytes:
    """Render translated paragraphs into a formatted US Letter PDF in memory."""
    safe_title = html.escape(title.strip() or "TechTranslate Summary")
    safe_audience = html.escape(audience_label.strip() or "General Audience")
    safe_overall = html.escape(overall_label.upper())

    sections_html: list[str] = []
    show_section_headers = len(paragraphs) > 1 or include_complexity_badges
    for para in paragraphs:
        header_html = ""
        if show_section_headers:
            parts: list[str] = []
            if len(paragraphs) > 1:
                parts.append(f"Section {para.index}")
            if include_complexity_badges and para.label:
                fg, bg = _BADGE_STYLES.get(para.label.upper(), ("#334155", "#e2e8f0"))
                score_str = (
                    f" ({para.complexity_score:.2f})" if para.complexity_score is not None else ""
                )
                parts.append(
                    f'<span class="badge" style="color:{fg};background-color:{bg};">'
                    f"Source Complexity: {html.escape(para.label.upper())}{score_str}</span>"
                )
            if parts:
                header_html = f'<div class="para-header">{" &nbsp;•&nbsp; ".join(parts)}</div>'

        body_html = _render_text_as_html_paragraphs(para.translated_text)
        sections_html.append(f'<div class="para-block">{header_html}{body_html}</div>')

    full_html = (
        f"<h1>{safe_title}</h1>"
        f'<div class="meta">'
        f"Target Audience: <b>{safe_audience}</b> &nbsp;|&nbsp; "
        f"Overall Source Complexity: <b>{safe_overall}</b> ({overall_score:.2f} / 1.00)"
        f"</div>"
        f"{''.join(sections_html)}"
    )

    import io

    story = pymupdf.Story(html=full_html, user_css=_PDF_CSS)
    mediabox = pymupdf.paper_rect("letter")
    margin = 54  # 0.75 inch
    where = mediabox + (margin, margin, -margin, -margin)

    buf = io.BytesIO()
    dw = pymupdf.DocumentWriter(buf)
    more = 1
    while more:
        dev = dw.begin_page(mediabox)
        more, _ = story.place(where)
        story.draw(dev)
        dw.end_page()
    dw.close()
    return buf.getvalue()
