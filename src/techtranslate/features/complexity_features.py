"""Extract readability, syntactic, acronym, and vocabulary difficulty features."""

from __future__ import annotations

import re
from dataclasses import dataclass

ACRONYM_PATTERN = re.compile(r"\b[A-Z]{2,}(?:-[A-Z0-9]+)?\b")


@dataclass
class ComplexityFeatures:
    """Core complexity signals extracted from a technical document."""

    word_count: int
    acronym_count: int
    acronym_density: float
    flesch_kincaid_grade: float | None = None
    gunning_fog: float | None = None
    smog_index: float | None = None
    rare_word_ratio: float | None = None


def extract_basic_features(text: str) -> ComplexityFeatures:
    """Compute baseline lexical and readability features (extend with spaCy/wordfreq)."""
    words = text.split()
    word_count = len(words)
    acronyms = ACRONYM_PATTERN.findall(text)
    acronym_density = len(acronyms) / word_count if word_count else 0.0

    fk_grade = fog = smog = None
    try:
        import textstat

        fk_grade = float(textstat.flesch_kincaid_grade(text))
        fog = float(textstat.gunning_fog(text))
        smog = float(textstat.smog_index(text))
    except ImportError:
        pass

    return ComplexityFeatures(
        word_count=word_count,
        acronym_count=len(acronyms),
        acronym_density=acronym_density,
        flesch_kincaid_grade=fk_grade,
        gunning_fog=fog,
        smog_index=smog,
    )
