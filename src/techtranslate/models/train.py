"""Train Ordinal (Proportional Odds) or One-vs-Rest Logistic Regression for paragraph complexity."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler

from techtranslate.models.ordinal import ProportionalOddsLogistic

CLASS_NAMES: tuple[str, ...] = ("LOW", "MED", "HIGH")


@dataclass
class TrainingResult:
    """Trained complexity model bundle plus evaluation metrics and learned weights."""

    model_type: str
    scaler: StandardScaler
    model: Any
    feature_names: list[str]
    metrics: dict[str, Any]
    weights: dict[str, Any]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train Ordinal (default) or OvR Logistic Regression for complexity classification."
    )
    parser.add_argument(
        "--model-type",
        choices=("ordinal", "ovr"),
        default="ordinal",
        help="Model formulation: 'ordinal' (Proportional Odds, default) or 'ovr' (3 binary models).",
    )
    parser.add_argument(
        "--arrays-dir",
        type=Path,
        default=Path("data/processed/arrays"),
        help="Directory containing X.npy, y_low.npy, y_med.npy, y_high.npy, y_multiclass.npy.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("checkpoints/complexity_model"),
        help="Directory where the trained model bundle, weights.json, and metrics.json are saved.",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Fraction of data held out for the stratified test split (default: 0.2).",
    )
    parser.add_argument(
        "--cv-folds",
        type=int,
        default=5,
        help="Number of stratified CV folds on the training split (default: 5).",
    )
    parser.add_argument(
        "--C",
        type=float,
        default=1.0,
        help="Inverse L2 regularization strength (default: 1.0).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible splits and model fitting (default: 42).",
    )
    return parser.parse_args()


def load_arrays(arrays_dir: Path) -> tuple[np.ndarray, dict[str, np.ndarray], np.ndarray, list[str]]:
    """Load feature matrix, binary OvR labels, multiclass labels, and feature names."""
    X = np.load(arrays_dir / "X.npy")
    y_ovr = {
        "LOW": np.load(arrays_dir / "y_low.npy"),
        "MED": np.load(arrays_dir / "y_med.npy"),
        "HIGH": np.load(arrays_dir / "y_high.npy"),
    }
    y_multiclass = np.load(arrays_dir / "y_multiclass.npy")
    meta = json.loads((arrays_dir / "feature_names.json").read_text(encoding="utf-8"))
    feature_names: list[str] = list(meta["feature_names"])
    return X, y_ovr, y_multiclass, feature_names


def fit_ovr_models(
    X_train: np.ndarray,
    y_ovr_train: dict[str, np.ndarray],
    C: float = 1.0,
    seed: int = 42,
) -> tuple[StandardScaler, dict[str, LogisticRegression]]:
    """Fit a StandardScaler on X_train and 3 independent binary LogisticRegression models."""
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)

    models: dict[str, LogisticRegression] = {}
    for cls_name in CLASS_NAMES:
        clf = LogisticRegression(C=C, max_iter=1000, random_state=seed, solver="lbfgs")
        clf.fit(X_train_scaled, y_ovr_train[cls_name])
        models[cls_name] = clf

    return scaler, models


def predict_ovr_proba(
    scaler: StandardScaler,
    models: dict[str, LogisticRegression],
    X: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute raw OvR probabilities, normalized probabilities, and argmax class indices."""
    X_scaled = scaler.transform(X)
    raw_probs = np.column_stack(
        [models[cls_name].predict_proba(X_scaled)[:, 1] for cls_name in CLASS_NAMES]
    )
    row_sums = np.clip(raw_probs.sum(axis=1, keepdims=True), 1e-12, None)
    norm_probs = raw_probs / row_sums
    preds = np.argmax(raw_probs, axis=1)
    return raw_probs, norm_probs, preds


def fit_ordinal_model(
    X_train: np.ndarray,
    y_mc_train: np.ndarray,
    C: float = 1.0,
) -> tuple[StandardScaler, ProportionalOddsLogistic]:
    """Fit a StandardScaler on X_train and a Proportional Odds Ordinal Logistic Regression model."""
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    model = ProportionalOddsLogistic(C=C).fit(X_train_scaled, y_mc_train)
    return scaler, model


def run_stratified_cv(
    X_train: np.ndarray,
    y_ovr_train: dict[str, np.ndarray],
    y_mc_train: np.ndarray,
    model_type: str = "ordinal",
    cv_folds: int = 5,
    C: float = 1.0,
    seed: int = 42,
) -> dict[str, Any]:
    """Run Stratified K-Fold CV on the training split (comparing Ordinal and OvR)."""
    skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=seed)
    primary_accs, primary_f1s = [], []
    ovr_accs, ovr_f1s = [], []

    for tr_idx, va_idx in skf.split(X_train, y_mc_train):
        # Ordinal Proportional Odds
        sc_ord, ord_m = fit_ordinal_model(X_train[tr_idx], y_mc_train[tr_idx], C=C)
        ord_preds = ord_m.predict(sc_ord.transform(X_train[va_idx]))

        # OvR baseline
        y_tr_ovr = {c: y_ovr_train[c][tr_idx] for c in CLASS_NAMES}
        sc_ovr, ovr_m = fit_ovr_models(X_train[tr_idx], y_tr_ovr, C=C, seed=seed)
        _, _, ovr_preds = predict_ovr_proba(sc_ovr, ovr_m, X_train[va_idx])

        chosen = ord_preds if model_type == "ordinal" else ovr_preds
        primary_accs.append(float(accuracy_score(y_mc_train[va_idx], chosen)))
        primary_f1s.append(float(f1_score(y_mc_train[va_idx], chosen, average="macro")))
        ovr_accs.append(float(accuracy_score(y_mc_train[va_idx], ovr_preds)))
        ovr_f1s.append(float(f1_score(y_mc_train[va_idx], ovr_preds, average="macro")))

    return {
        "cv_folds": cv_folds,
        "accuracy_mean": float(np.mean(primary_accs)),
        "accuracy_std": float(np.std(primary_accs)),
        "macro_f1_mean": float(np.mean(primary_f1s)),
        "macro_f1_std": float(np.std(primary_f1s)),
        "ovr_baseline_accuracy_mean": float(np.mean(ovr_accs)),
        "ovr_baseline_macro_f1_mean": float(np.mean(ovr_f1s)),
    }


def train_and_evaluate(
    arrays_dir: Path,
    output_dir: Path,
    model_type: str = "ordinal",
    test_size: float = 0.2,
    cv_folds: int = 5,
    C: float = 1.0,
    seed: int = 42,
) -> TrainingResult:
    """Full pipeline: load arrays, stratified split, CV, fit model, evaluate, and save."""
    X, y_ovr, y_mc, feature_names = load_arrays(arrays_dir)

    indices = np.arange(len(y_mc))
    train_idx, test_idx = train_test_split(
        indices,
        test_size=test_size,
        stratify=y_mc,
        random_state=seed,
    )

    X_train, X_test = X[train_idx], X[test_idx]
    y_mc_train, y_mc_test = y_mc[train_idx], y_mc[test_idx]
    y_ovr_train = {c: y_ovr[c][train_idx] for c in CLASS_NAMES}
    y_ovr_test = {c: y_ovr[c][test_idx] for c in CLASS_NAMES}

    cv_metrics = run_stratified_cv(
        X_train, y_ovr_train, y_mc_train, model_type=model_type, cv_folds=cv_folds, C=C, seed=seed
    )

    if model_type == "ordinal":
        scaler, model = fit_ordinal_model(X_train, y_mc_train, C=C)
        test_probs = model.predict_proba(scaler.transform(X_test))
        test_preds = np.argmax(test_probs, axis=1)

        weights: dict[str, Any] = {
            "model_type": "ordinal",
            "shared_weights": {
                fname: float(w) for fname, w in zip(feature_names, model.coef_, strict=True)
            },
            "thresholds": {
                "theta_1_low_med": float(model.thresholds_[0]),
                "theta_2_med_high": float(model.thresholds_[1]),
            },
        }
        bundle = {
            "model_type": "ordinal",
            "scaler": scaler,
            "model": model,
            "feature_names": feature_names,
            "class_names": list(CLASS_NAMES),
        }
        bundle_name = "ordinal_logreg_bundle.joblib"
    else:
        scaler, model = fit_ovr_models(X_train, y_ovr_train, C=C, seed=seed)
        test_probs, _, test_preds = predict_ovr_proba(scaler, model, X_test)

        weights = {}
        for cls_name in CLASS_NAMES:
            clf = model[cls_name]
            w_map = {
                fname: float(coef)
                for fname, coef in zip(feature_names, clf.coef_[0], strict=True)
            }
            w_map["intercept"] = float(clf.intercept_[0])
            weights[cls_name] = w_map
        bundle = {
            "model_type": "ovr",
            "scaler": scaler,
            "models": model,
            "feature_names": feature_names,
            "class_names": list(CLASS_NAMES),
        }
        bundle_name = "ovr_logreg_bundle.joblib"

    per_class_auc = {
        cls_name: float(roc_auc_score(y_ovr_test[cls_name], test_probs[:, i]))
        for i, cls_name in enumerate(CLASS_NAMES)
    }

    report_dict = classification_report(
        y_mc_test,
        test_preds,
        target_names=list(CLASS_NAMES),
        output_dict=True,
    )
    cm = confusion_matrix(y_mc_test, test_preds).tolist()

    metrics: dict[str, Any] = {
        "model_type": model_type,
        "train_samples": int(len(train_idx)),
        "test_samples": int(len(test_idx)),
        "C": C,
        "seed": seed,
        "cv": cv_metrics,
        "test_accuracy": float(accuracy_score(y_mc_test, test_preds)),
        "test_macro_f1": float(f1_score(y_mc_test, test_preds, average="macro")),
        "per_class_roc_auc": per_class_auc,
        "classification_report": report_dict,
        "confusion_matrix": cm,
        "confusion_matrix_labels": list(CLASS_NAMES),
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, output_dir / bundle_name)
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (output_dir / "weights.json").write_text(json.dumps(weights, indent=2), encoding="utf-8")

    return TrainingResult(
        model_type=model_type,
        scaler=scaler,
        model=model,
        feature_names=feature_names,
        metrics=metrics,
        weights=weights,
    )


def print_report(result: TrainingResult, output_dir: Path) -> None:
    m = result.metrics
    cv = m["cv"]
    title = (
        "Ordinal Logistic Regression (Proportional Odds)"
        if result.model_type == "ordinal"
        else "3-Model One-vs-Rest (OvR) Logistic Regression"
    )
    print(f"=== {title} ===")
    print(f"Train samples: {m['train_samples']} | Held-out Test samples: {m['test_samples']} | C={m['C']}")
    print(
        f"\n{cv['cv_folds']}-Fold Stratified CV (on train split):"
        f"\n  {result.model_type:8s} -> Accuracy: {cv['accuracy_mean']:.4f} ± {cv['accuracy_std']:.4f}"
        f" | Macro-F1: {cv['macro_f1_mean']:.4f} ± {cv['macro_f1_std']:.4f}"
        f"\n  OvR ref  -> Accuracy: {cv['ovr_baseline_accuracy_mean']:.4f}"
        f" | Macro-F1: {cv['ovr_baseline_macro_f1_mean']:.4f}"
    )
    print(
        f"\nHeld-Out Test Set:"
        f"\n  Accuracy : {m['test_accuracy']:.4f}"
        f"\n  Macro-F1 : {m['test_macro_f1']:.4f}"
    )

    print("\nPer-Class Test ROC-AUC:")
    for cls_name in CLASS_NAMES:
        print(f"  {cls_name:4s} vs Rest -> ROC-AUC: {m['per_class_roc_auc'][cls_name]:.4f}")

    print("\nConfusion Matrix (rows=True, cols=Pred: LOW, MED, HIGH):")
    for cls_name, row in zip(CLASS_NAMES, m["confusion_matrix"], strict=True):
        print(f"  True {cls_name:4s}: {row}")

    if result.model_type == "ordinal":
        th = result.weights["thresholds"]
        print(
            f"\nLearned Thresholds: theta_1 (LOW|MED) = {th['theta_1_low_med']:+.3f}, "
            f"theta_2 (MED|HIGH) = {th['theta_2_med_high']:+.3f}"
        )
        print("Learned Shared Standardized Weights:")
        for fname in result.feature_names:
            print(f"  {fname:24s}: {result.weights['shared_weights'][fname]:+9.3f}")

    print(f"\nSaved model bundle & reports to: {output_dir}")


def main() -> None:
    args = parse_args()
    result = train_and_evaluate(
        arrays_dir=args.arrays_dir,
        output_dir=args.output_dir,
        model_type=args.model_type,
        test_size=args.test_size,
        cv_folds=args.cv_folds,
        C=args.C,
        seed=args.seed,
    )
    print_report(result, args.output_dir)


if __name__ == "__main__":
    main()
