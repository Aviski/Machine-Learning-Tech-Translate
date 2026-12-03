"""Quality filtering and deduplication implementing docs/data_acquisition.md Section 4.

Checklist enforced:
1. Extractable text vs. scanned PDFs (>= 100 chars/page)
2. Length bounds (300 to 40,000 words, or chunk long ICDs/specs by section heading)
3. Alpha-character ratio (>= 0.65)
4. English language verification (en)
5. Exact (SHA-256) and near-duplicate (5-gram Jaccard) deduplication
6. Boilerplate stripping (handled in pdf_extractor.py & chunker.py)
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

WORD_TOKEN_RE = re.compile(r"[a-z]+")

ENGLISH_STOPWORDS = frozenset(
    {
        "the",
        "of",
        "and",
        "to",
        "in",
        "is",
        "for",
        "that",
        "as",
        "with",
        "be",
        "by",
        "on",
        "are",
        "this",
        "from",
        "or",
        "an",
        "at",
        "which",
        "not",
        "can",
        "must",
        "should",
        "will",
        "have",
        "has",
        "may",
        "used",
        "each",
    }
)


@dataclass
class QualityReport:
    """Outcome of quality checks for a single extracted document or chunk."""

    passed: bool
    word_count: int
    alpha_ratio: float
    is_english: bool
    exceeds_max_words: bool
    reasons: list[str]


def compute_alpha_ratio(text: str) -> float:
    """Return fraction of non-whitespace characters that are alphabetic."""
    non_space_chars = [ch for ch in text if not ch.isspace()]
    if not non_space_chars:
        return 0.0
    alpha_chars = sum(1 for ch in non_space_chars if ch.isalpha())
    return alpha_chars / len(non_space_chars)


def is_english_text(text: str, *, min_stopword_ratio: float = 0.08, min_ascii_alpha: float = 0.85) -> bool:
    """Offline heuristic verifying English technical text (no external model downloads)."""
    alpha_chars = [ch for ch in text if ch.isalpha()]
    if len(alpha_chars) < 40:
        return False
    ascii_alpha = sum(1 for ch in alpha_chars if ch.isascii())
    if (ascii_alpha / len(alpha_chars)) < min_ascii_alpha:
        return False

    tokens = WORD_TOKEN_RE.findall(text.lower())
    if len(tokens) < 20:
        return False
    stop_hits = sum(1 for tok in tokens if tok in ENGLISH_STOPWORDS)
    return (stop_hits / len(tokens)) >= min_stopword_ratio


def compute_text_sha256(text: str) -> str:
    """Compute SHA-256 hash of normalized text for exact deduplication."""
    normalized = " ".join(text.lower().split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def build_word_shingles(text: str, *, k: int = 5, max_tokens: int = 4000) -> frozenset[tuple[str, ...]]:
    """Create a set of k-word shingles for fast near-duplicate detection."""
    tokens = WORD_TOKEN_RE.findall(text.lower())[:max_tokens]
    if len(tokens) < k:
        return frozenset()
    return frozenset(tuple(tokens[i : i + k]) for i in range(len(tokens) - k + 1))


def jaccard_similarity(a: frozenset[tuple[str, ...]], b: frozenset[tuple[str, ...]]) -> float:
    """Compute Jaccard similarity between two shingle sets."""
    if not a or not b:
        return 0.0
    inter = len(a & b)
    union = len(a | b)
    return inter / union if union else 0.0


def evaluate_document_quality(
    text: str,
    *,
    min_words: int = 300,
    max_words: int = 40000,
    allow_chunking_long_docs: bool = True,
    min_alpha_ratio: float = 0.65,
    chars_per_page: float | None = None,
    min_chars_per_page: float = 100.0,
    require_english: bool = True,
) -> QualityReport:
    """Check whether extracted document text meets Section 4 quality thresholds."""
    words = text.split()
    word_count = len(words)
    alpha_ratio = compute_alpha_ratio(text)
    english_ok = is_english_text(text) if require_english else True
    exceeds_max = word_count > max_words

    reasons: list[str] = []
    if chars_per_page is not None and chars_per_page < min_chars_per_page:
        reasons.append(
            f"likely_scanned_pdf ({chars_per_page:.1f} < {min_chars_per_page:.1f} chars/page)"
        )
    if word_count < min_words:
        reasons.append(f"too_short ({word_count} < {min_words})")
    if exceeds_max and not allow_chunking_long_docs:
        reasons.append(f"too_long ({word_count} > {max_words})")
    if alpha_ratio < min_alpha_ratio:
        reasons.append(f"low_alpha_ratio ({alpha_ratio:.2f} < {min_alpha_ratio:.2f})")
    if require_english and not english_ok:
        reasons.append("non_english_text")

    return QualityReport(
        passed=len(reasons) == 0,
        word_count=word_count,
        alpha_ratio=alpha_ratio,
        is_english=english_ok,
        exceeds_max_words=exceeds_max,
        reasons=reasons,
    )


def evaluate_chunk_quality(
    text: str,
    *,
    min_words: int = 30,
    max_words: int | None = None,
    min_alpha_ratio: float = 0.65,
    require_english: bool = True,
) -> QualityReport:
    """Check whether a single section chunk meets cleanliness thresholds."""
    return evaluate_document_quality(
        text,
        min_words=min_words,
        max_words=max_words if max_words is not None else 1_000_000,
        allow_chunking_long_docs=(max_words is None),
        min_alpha_ratio=min_alpha_ratio,
        require_english=require_english,
    )
