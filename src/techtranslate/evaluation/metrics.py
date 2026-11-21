"""Evaluation metrics comparing complexity-guided outputs against the baseline LLM."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class EvaluationResult:
    """Aggregated automatic evaluation scores for a generated outline."""

    source_fk_grade: float | None
    output_fk_grade: float | None
    grade_reduction: float | None
    bertscore_f1: float | None = None
    sari: float | None = None


def evaluate_readability_shift(source_text: str, output_text: str) -> EvaluationResult:
    """Measure readability grade reduction between source and rewritten output."""
    import textstat

    src_grade = float(textstat.flesch_kincaid_grade(source_text))
    out_grade = float(textstat.flesch_kincaid_grade(output_text))
    return EvaluationResult(
        source_fk_grade=src_grade,
        output_fk_grade=out_grade,
        grade_reduction=src_grade - out_grade,
    )
