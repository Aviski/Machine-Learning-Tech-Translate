"""Complexity-guided LLM outline generator conditioned on ML scores & audience."""

from __future__ import annotations

from pathlib import Path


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
) -> str:
    """Populate the complexity-guided outline prompt template."""
    template = template_path.read_text(encoding="utf-8")
    jargon_str = ", ".join(detected_jargon) if detected_jargon else "None detected"
    return template.format(
        document_text=document_text,
        audience_label=audience_label,
        audience_focus=audience_focus,
        complexity_score=complexity_score,
        simplification_level=simplification_level,
        target_grade_level=target_grade_level,
        detected_jargon=jargon_str,
    )
