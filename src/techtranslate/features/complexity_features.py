"""Extract readability, syntactic, acronym, math-symbol, and vocabulary difficulty features."""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

ACRONYM_PATTERN = re.compile(r"\b(?:[A-Z]{2,}(?:[0-9]+[A-Z]*)?|[A-Z][a-z]?[A-Z]{2,})\b")

MATH_SYMBOL_PATTERN = re.compile(
    r"[=<>≤≥±×÷∑∏∫√∞≈≠∈∉∀∃λμσθαβγδϵεΩΔΦΨ∧∨¬→←↔ℝℤℂ𝔽·]"
    r"|<<|>>|\^[0-9a-zA-Z(\-]"
    r"|\bO\([^)]+\)|\[\[[^\]]+\]\]|\b\d+\s*[x×]\s*10\^?\d*|\b2\^\d+"
)

ABBREV_PATTERN = re.compile(
    r"\b(e\.g|i\.e|vs|etc|Dr|Mr|Ms|Prof|Fig|Sec|Eq|al|No|Vol)\.",
    re.IGNORECASE,
)

FEATURE_NAMES: tuple[str, ...] = (
    "avg_words_per_sentence",
    "flesch_kincaid_grade",
    "gunning_fog",
    "acronym_count",
    "acronym_density",
    "math_symbol_count",
    "math_symbol_density",
    "rare_word_ratio",
    "mean_zipf_frequency",
    "mean_word_length",
)

LABEL_TO_INT: dict[str, int] = {"LOW": 0, "MED": 1, "HIGH": 2}
INT_TO_LABEL: dict[int, str] = {0: "LOW", 1: "MED", 2: "HIGH"}


@dataclass
class ComplexityFeatures:
    """Core complexity signals extracted from a technical paragraph."""

    word_count: int
    sentence_count: int
    avg_words_per_sentence: float
    flesch_kincaid_grade: float
    gunning_fog: float
    acronym_count: int
    acronym_density: float
    math_symbol_count: int
    math_symbol_density: float
    rare_word_ratio: float
    mean_zipf_frequency: float
    mean_word_length: float
    smog_index: float | None = None

    def to_vector(self) -> np.ndarray:
        """Return the 10-element float64 model feature vector (excluding raw word_count)."""
        return np.array(
            [
                self.avg_words_per_sentence,
                self.flesch_kincaid_grade,
                self.gunning_fog,
                float(self.acronym_count),
                self.acronym_density,
                float(self.math_symbol_count),
                self.math_symbol_density,
                self.rare_word_ratio,
                self.mean_zipf_frequency,
                self.mean_word_length,
            ],
            dtype=np.float64,
        )

    def to_dict(self) -> dict[str, float | int]:
        """Return all features (including diagnostic counts) as a plain dictionary."""
        return {
            "word_count": self.word_count,
            "sentence_count": self.sentence_count,
            "avg_words_per_sentence": self.avg_words_per_sentence,
            "flesch_kincaid_grade": self.flesch_kincaid_grade,
            "gunning_fog": self.gunning_fog,
            "acronym_count": self.acronym_count,
            "acronym_density": self.acronym_density,
            "math_symbol_count": self.math_symbol_count,
            "math_symbol_density": self.math_symbol_density,
            "rare_word_ratio": self.rare_word_ratio,
            "mean_zipf_frequency": self.mean_zipf_frequency,
            "mean_word_length": self.mean_word_length,
        }


def split_sentences(text: str) -> list[str]:
    """Split text into sentences while avoiding common abbreviations."""
    cleaned = text.strip()
    if not cleaned:
        return []
    protected = ABBREV_PATTERN.sub(r"\1<DOT>", cleaned)
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9(\"'\[])", protected)
    sents = [s.replace("<DOT>", ".").strip() for s in parts if s.strip()]
    return sents or [cleaned]


def _compute_vocab_difficulty(alpha_words: list[str], rare_zipf_threshold: float = 3.5) -> tuple[float, float]:
    """Compute (rare_word_ratio, mean_zipf_frequency) for content words (len >= 4)."""
    content_words = [w.lower() for w in alpha_words if len(w) >= 4]
    if not content_words:
        return 0.0, 0.0

    try:
        from wordfreq import zipf_frequency

        zipfs = [float(zipf_frequency(w, "en")) for w in content_words]
        rare_ratio = sum(1 for z in zipfs if z < rare_zipf_threshold) / len(zipfs)
        mean_zipf = sum(zipfs) / len(zipfs)
        return rare_ratio, mean_zipf
    except ImportError:
        # Fallback proxy if wordfreq is unavailable: words of length >= 10
        rare_ratio = sum(1 for w in content_words if len(w) >= 10) / len(content_words)
        return rare_ratio, 0.0


def _count_syllables(word: str) -> int:
    """Estimate English syllable count for a single alphabetic word."""
    w = re.sub(r"[^a-z]", "", word.lower())
    if not w:
        return 0
    if len(w) <= 3:
        return 1
    w = re.sub(r"(?:[^laeiouy]es|ed|[^laeiouy]e)$", "", w)
    w = re.sub(r"^y", "", w)
    vowels = re.findall(r"[aeiouy]{1,2}", w)
    return max(1, len(vowels))


def _compute_readability_fallback(
    alpha_words: list[str], sentence_count: int
) -> tuple[float, float]:
    """Compute (flesch_kincaid_grade, gunning_fog) without external corpus downloads."""
    n_words = len(alpha_words)
    if n_words == 0 or sentence_count == 0:
        return 0.0, 0.0
    syllables = [_count_syllables(w) for w in alpha_words]
    total_syllables = sum(syllables)
    complex_words = sum(1 for s in syllables if s >= 3)
    wps = n_words / sentence_count
    fk = 0.39 * wps + 11.8 * (total_syllables / n_words) - 15.59
    fog = 0.4 * (wps + 100.0 * (complex_words / n_words))
    return float(fk), float(fog)


_TEXTSTAT_READY: bool | None = None


def _can_use_textstat() -> bool:
    """Check once whether textstat (and its nltk cmudict dependency) is available locally."""
    global _TEXTSTAT_READY
    if _TEXTSTAT_READY is not None:
        return _TEXTSTAT_READY
    try:
        import nltk
        import textstat  # noqa: F401

        nltk.data.find("corpora/cmudict")
        _TEXTSTAT_READY = True
    except (ImportError, LookupError):
        _TEXTSTAT_READY = False
    return _TEXTSTAT_READY


def extract_basic_features(text: str, rare_zipf_threshold: float = 3.5) -> ComplexityFeatures:
    """Compute the 10 core complexity features (plus diagnostic counts) for a paragraph."""
    cleaned = text.strip()
    words = re.findall(r"[A-Za-z0-9_'-]+", cleaned)
    alpha_words = re.findall(r"[A-Za-z]+", cleaned)
    word_count = len(words)

    sents = split_sentences(cleaned)
    sentence_count = len(sents)
    avg_wps = (word_count / sentence_count) if sentence_count else 0.0

    acronyms = ACRONYM_PATTERN.findall(cleaned)
    acronym_count = len(acronyms)
    acronym_density = (acronym_count / word_count) if word_count else 0.0

    math_matches = MATH_SYMBOL_PATTERN.findall(cleaned)
    math_symbol_count = len(math_matches)
    math_symbol_density = (math_symbol_count / word_count) if word_count else 0.0

    mean_word_length = (
        sum(len(w) for w in alpha_words) / len(alpha_words) if alpha_words else 0.0
    )
    rare_word_ratio, mean_zipf = _compute_vocab_difficulty(
        alpha_words, rare_zipf_threshold=rare_zipf_threshold
    )

    fk_grade = 0.0
    fog = 0.0
    smog: float | None = None
    if cleaned:
        if _can_use_textstat():
            import textstat

            fk_grade = float(textstat.flesch_kincaid_grade(cleaned))
            fog = float(textstat.gunning_fog(cleaned))
            smog = float(textstat.smog_index(cleaned))
        else:
            fk_grade, fog = _compute_readability_fallback(alpha_words, sentence_count)

    return ComplexityFeatures(
        word_count=word_count,
        sentence_count=sentence_count,
        avg_words_per_sentence=avg_wps,
        flesch_kincaid_grade=fk_grade,
        gunning_fog=fog,
        acronym_count=acronym_count,
        acronym_density=acronym_density,
        math_symbol_count=math_symbol_count,
        math_symbol_density=math_symbol_density,
        rare_word_ratio=rare_word_ratio,
        mean_zipf_frequency=mean_zipf,
        mean_word_length=mean_word_length,
        smog_index=smog,
    )
