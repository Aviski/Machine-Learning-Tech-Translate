"""Inference helpers for scoring paragraph technicality and simplification level."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from techtranslate.features.complexity_features import extract_basic_features

DEFAULT_BUNDLE_PATH = Path("checkpoints/complexity_model/ordinal_logreg_bundle.joblib")


@dataclass
class ComplexityPrediction:
    """Predicted technicality label, probabilities, and simplification level."""

    label: str
    complexity_score: float
    simplification_level: str
    raw_probabilities: dict[str, float]
    normalized_probabilities: dict[str, float]
    latent_score: float | None = None


def map_score_to_level(score: float) -> str:
    """Map a normalized [0, 1] complexity score to a discrete simplification tier."""
    if score < 0.35:
        return "light"
    if score < 0.70:
        return "moderate"
    return "heavy"


def load_model_bundle(bundle_path: Path = DEFAULT_BUNDLE_PATH) -> dict[str, Any]:
    """Load a saved complexity model bundle (ordinal or ovr)."""
    return joblib.load(bundle_path)


# Backward-compatible alias
load_ovr_bundle = load_model_bundle


def predict_from_vector(
    vec: np.ndarray,
    bundle: dict[str, Any],
) -> ComplexityPrediction:
    """Predict complexity from a single (10,) feature vector using Ordinal or OvR models."""
    scaler = bundle["scaler"]
    class_names: list[str] = list(bundle["class_names"])
    model_type = bundle.get("model_type", "ovr")

    X = np.asarray(vec, dtype=np.float64).reshape(1, -1)
    X_scaled = scaler.transform(X)

    latent_score: float | None = None
    if model_type == "ordinal":
        model = bundle["model"]
        probs_arr = model.predict_proba(X_scaled)[0]
        raw_probs_arr = probs_arr
        norm_probs_arr = probs_arr
        latent_score = float(model.decision_function(X_scaled)[0])
    else:
        models = bundle["models"]
        raw_probs_arr = np.array(
            [float(models[cls_name].predict_proba(X_scaled)[0, 1]) for cls_name in class_names],
            dtype=np.float64,
        )
        total = max(float(raw_probs_arr.sum()), 1e-12)
        norm_probs_arr = raw_probs_arr / total

    best_idx = int(np.argmax(raw_probs_arr))
    label = class_names[best_idx]

    raw_probs = {c: float(p) for c, p in zip(class_names, raw_probs_arr, strict=True)}
    norm_probs = {c: float(p) for c, p in zip(class_names, norm_probs_arr, strict=True)}

    # Expected ordinal score in [0, 1]: LOW=0.0, MED=0.5, HIGH=1.0
    score = (
        0.0 * norm_probs.get("LOW", 0.0)
        + 0.5 * norm_probs.get("MED", 0.0)
        + 1.0 * norm_probs.get("HIGH", 0.0)
    )

    return ComplexityPrediction(
        label=label,
        complexity_score=float(score),
        simplification_level=map_score_to_level(float(score)),
        raw_probabilities=raw_probs,
        normalized_probabilities=norm_probs,
        latent_score=latent_score,
    )


def predict_paragraph(
    text: str,
    bundle_path: Path = DEFAULT_BUNDLE_PATH,
) -> ComplexityPrediction:
    """Extract features from a raw paragraph and classify it with the trained model."""
    bundle = load_model_bundle(bundle_path)
    vec = extract_basic_features(text).to_vector()
    return predict_from_vector(vec, bundle)
