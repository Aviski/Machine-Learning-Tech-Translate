"""Quality filtering for extracted technical documents."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class QualityReport:
    """Outcome of quality checks for a single extracted document."""

    passed: bool
    word_count: int
    alpha_ratio: float
    reasons: list[str]


def evaluate_document_quality(
    text: str,
    *,
    min_words: int = 300,
    max_words: int = 40000,
    min_alpha_ratio: float = 0.65,
) -> QualityReport:
    """Check whether extracted document text meets basic cleanliness thresholds."""
    words = text.split()
    word_count = len(words)
    non_space_chars = [ch for ch in text if not ch.isspace()]
    alpha_chars = sum(1 for ch in non_space_chars if ch.isalpha())
    alpha_ratio = alpha_chars / len(non_space_chars) if non_space_chars else 0.0

    reasons: list[str] = []
    if word_count < min_words:
        reasons.append(f"too_short ({word_count} < {min_words})")
    if word_count > max_words:
        reasons.append(f"too_long ({word_count} > {max_words})")
    if alpha_ratio < min_alpha_ratio:
        reasons.append(f"low_alpha_ratio ({alpha_ratio:.2f} < {min_alpha_ratio:.2f})")

    return QualityReport(
        passed=len(reasons) == 0,
        word_count=word_count,
        alpha_ratio=alpha_ratio,
        reasons=reasons,
    )
