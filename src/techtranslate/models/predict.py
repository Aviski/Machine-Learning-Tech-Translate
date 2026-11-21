"""Inference helpers for scoring technicality and required simplification level."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class ComplexityPrediction:
    """Predicted technicality score and simplification level for a document."""

    complexity_score: float
    simplification_level: str


def map_score_to_level(score: float) -> str:
    """Map a normalized [0, 1] complexity score to a discrete simplification tier."""
    if score < 0.35:
        return "light"
    if score < 0.70:
        return "moderate"
    return "heavy"
