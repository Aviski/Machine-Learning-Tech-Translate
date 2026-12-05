#!/usr/bin/env python3
"""Generate evaluation plots for the 3-model One-vs-Rest Logistic Regression pipeline.

Outputs (under checkpoints/complexity_model/plots/):
  1. training_curves_over_epochs.png  -- Train/Test Log-Loss, Accuracy %, and Macro-F1 % over epochs
  2. confusion_matrix_and_metrics.png -- Held-out Test Confusion Matrix + Per-Class Precision/Recall/F1
  3. ovr_roc_curves.png               -- ROC Curves & AUC for LOW vs Rest, MED vs Rest, HIGH vs Rest
  4. feature_weights.png              -- Learned standardized feature weights across the 3 models
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    log_loss,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from techtranslate.models.predict import load_ovr_bundle  # noqa: E402
from techtranslate.models.train import CLASS_NAMES, load_arrays, predict_ovr_proba  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot OvR Logistic Regression metrics and curves.")
    parser.add_argument("--arrays-dir", type=Path, default=REPO_ROOT / "data/processed/arrays")
    parser.add_argument("--ckpt-dir", type=Path, default=REPO_ROOT / "checkpoints/complexity_model")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def compute_epoch_curves(
    X_train_s: np.ndarray,
    X_test_s: np.ndarray,
    y_ovr_train: dict[str, np.ndarray],
    y_ovr_test: dict[str, np.ndarray],
    y_mc_train: np.ndarray,
    y_mc_test: np.ndarray,
    epochs: int = 100,
    seed: int = 42,
) -> dict[str, list[float]]:
    """Train 3 OvR logistic regression models step-by-step via SGD (log_loss) to record epoch metrics."""
    rng = np.random.default_rng(seed)
    models = {
        c: SGDClassifier(
            loss="log_loss",
            penalty="l2",
            alpha=1.0 / len(X_train_s),  # matches LogisticRegression(C=1.0)
            learning_rate="constant",
            eta0=0.05,
            random_state=seed,
        )
        for c in CLASS_NAMES
    }

    hist: dict[str, list[float]] = {
        "epoch": [],
        "train_loss": [],
        "test_loss": [],
        "train_acc": [],
        "test_acc": [],
        "train_f1": [],
        "test_f1": [],
    }

    classes_bin = np.array([0, 1], dtype=np.int64)
    for ep in range(1, epochs + 1):
        perm = rng.permutation(len(X_train_s))
        X_shuf = X_train_s[perm]
        for c in CLASS_NAMES:
            y_shuf = y_ovr_train[c][perm]
            if ep == 1:
                models[c].partial_fit(X_shuf, y_shuf, classes=classes_bin)
            else:
                models[c].partial_fit(X_shuf, y_shuf)

        tr_probs = np.column_stack([models[c].predict_proba(X_train_s)[:, 1] for c in CLASS_NAMES])
        te_probs = np.column_stack([models[c].predict_proba(X_test_s)[:, 1] for c in CLASS_NAMES])

        tr_loss = float(np.mean([log_loss(y_ovr_train[c], tr_probs[:, i]) for i, c in enumerate(CLASS_NAMES)]))
        te_loss = float(np.mean([log_loss(y_ovr_test[c], te_probs[:, i]) for i, c in enumerate(CLASS_NAMES)]))

        tr_preds = np.argmax(tr_probs, axis=1)
        te_preds = np.argmax(te_probs, axis=1)

        hist["epoch"].append(ep)
        hist["train_loss"].append(tr_loss)
        hist["test_loss"].append(te_loss)
        hist["train_acc"].append(100.0 * float(accuracy_score(y_mc_train, tr_preds)))
        hist["test_acc"].append(100.0 * float(accuracy_score(y_mc_test, te_preds)))
        hist["train_f1"].append(100.0 * float(f1_score(y_mc_train, tr_preds, average="macro")))
        hist["test_f1"].append(100.0 * float(f1_score(y_mc_test, te_preds, average="macro")))

    return hist


def plot_epoch_curves(hist: dict[str, list[float]], out_path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5), dpi=150)
    epochs = hist["epoch"]

    ax1.plot(epochs, hist["train_loss"], label="Train Mean OvR Log-Loss", color="#2563eb", lw=2)
    ax1.plot(epochs, hist["test_loss"], label="Test Mean OvR Log-Loss", color="#dc2626", lw=2, linestyle="--")
    ax1.set_title("OvR Logistic Regression Loss Over Epochs", fontsize=12, fontweight="bold")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Mean Binary Cross-Entropy Loss")
    ax1.grid(alpha=0.3)
    ax1.legend()

    ax2.plot(epochs, hist["train_acc"], label="Train Accuracy (%)", color="#2563eb", lw=2)
    ax2.plot(epochs, hist["test_acc"], label="Test Accuracy (%)", color="#dc2626", lw=2)
    ax2.plot(epochs, hist["test_f1"], label="Test Macro-F1 (%)", color="#16a34a", lw=2, linestyle="--")
    ax2.set_title("Accuracy & Macro-F1 Over Epochs", fontsize=12, fontweight="bold")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Score (%)")
    ax2.set_ylim(50, 100)
    ax2.grid(alpha=0.3)
    ax2.legend()

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_cm_and_metrics(metrics: dict, out_path: Path) -> None:
    cm = np.array(metrics["confusion_matrix"], dtype=int)
    cm_pct = cm / np.clip(cm.sum(axis=1, keepdims=True), 1, None) * 100.0
    report = metrics["classification_report"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5), dpi=150)

    im = ax1.imshow(cm, cmap="Blues")
    ax1.set_xticks(range(len(CLASS_NAMES)))
    ax1.set_yticks(range(len(CLASS_NAMES)))
    ax1.set_xticklabels(CLASS_NAMES)
    ax1.set_yticklabels(CLASS_NAMES)
    ax1.set_xlabel("Predicted Label")
    ax1.set_ylabel("True Label")
    ax1.set_title(
        f"Held-Out Test Confusion Matrix (n={metrics['test_samples']})\n"
        f"Accuracy: {metrics['test_accuracy']*100:.2f}% | Macro-F1: {metrics['test_macro_f1']*100:.2f}%",
        fontsize=11,
        fontweight="bold",
    )
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            color = "white" if cm[i, j] > thresh else "black"
            ax1.text(
                j, i, f"{cm[i, j]}\n({cm_pct[i, j]:.1f}%)",
                ha="center", va="center", color=color, fontsize=10, fontweight="bold",
            )
    fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04)

    x = np.arange(len(CLASS_NAMES))
    width = 0.25
    prec = [report[c]["precision"] * 100 for c in CLASS_NAMES]
    rec = [report[c]["recall"] * 100 for c in CLASS_NAMES]
    f1s = [report[c]["f1-score"] * 100 for c in CLASS_NAMES]

    b1 = ax2.bar(x - width, prec, width, label="Precision", color="#3b82f6")
    b2 = ax2.bar(x, rec, width, label="Recall", color="#f59e0b")
    b3 = ax2.bar(x + width, f1s, width, label="F1-Score", color="#10b981")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.1f}%", ha="center", va="bottom", fontsize=8)

    ax2.set_xticks(x)
    ax2.set_xticklabels(CLASS_NAMES)
    ax2.set_ylim(0, 112)
    ax2.set_ylabel("Score (%)")
    ax2.set_title("Per-Class Precision, Recall & F1-Score (Test Set)", fontsize=11, fontweight="bold")
    ax2.grid(axis="y", alpha=0.3)
    ax2.legend(loc="lower right")

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_roc_curves(
    raw_probs: np.ndarray,
    y_ovr_test: dict[str, np.ndarray],
    out_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(7, 5.5), dpi=150)
    colors = {"LOW": "#2563eb", "MED": "#f59e0b", "HIGH": "#dc2626"}

    for i, c in enumerate(CLASS_NAMES):
        fpr, tpr, _ = roc_curve(y_ovr_test[c], raw_probs[:, i])
        auc = roc_auc_score(y_ovr_test[c], raw_probs[:, i])
        ax.plot(fpr, tpr, lw=2.2, color=colors[c], label=f"Model {c} vs. Rest (AUC = {auc:.3f})")

    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", lw=1.2, label="Random Chance (AUC = 0.500)")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("One-vs-Rest Binary ROC Curves (Held-Out Test Set)", fontsize=12, fontweight="bold")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right")

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_feature_weights(weights: dict[str, dict[str, float]], feature_names: list[str], out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 6), dpi=150)
    y = np.arange(len(feature_names))
    height = 0.25

    w_low = [weights["LOW"][f] for f in feature_names]
    w_med = [weights["MED"][f] for f in feature_names]
    w_high = [weights["HIGH"][f] for f in feature_names]

    ax.barh(y + height, w_low, height, label="Model LOW", color="#2563eb")
    ax.barh(y, w_med, height, label="Model MED", color="#f59e0b")
    ax.barh(y - height, w_high, height, label="Model HIGH", color="#dc2626")

    ax.axvline(0, color="black", lw=0.9)
    ax.set_yticks(y)
    ax.set_yticklabels(feature_names)
    ax.set_xlabel("Standardized Logistic Regression Weight")
    ax.set_title("Learned Feature Weights Across the 3 OvR Models", fontsize=12, fontweight="bold")
    ax.grid(axis="x", alpha=0.3)
    ax.legend()

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    plots_dir = args.ckpt_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    X, y_ovr, y_mc, feature_names = load_arrays(args.arrays_dir)
    metrics = json.loads((args.ckpt_dir / "metrics.json").read_text(encoding="utf-8"))
    weights = json.loads((args.ckpt_dir / "weights.json").read_text(encoding="utf-8"))
    bundle = load_ovr_bundle(args.ckpt_dir / "ovr_logreg_bundle.joblib")

    indices = np.arange(len(y_mc))
    train_idx, test_idx = train_test_split(
        indices, test_size=0.2, stratify=y_mc, random_state=args.seed
    )
    X_train, X_test = X[train_idx], X[test_idx]
    y_mc_train, y_mc_test = y_mc[train_idx], y_mc[test_idx]
    y_ovr_train = {c: y_ovr[c][train_idx] for c in CLASS_NAMES}
    y_ovr_test = {c: y_ovr[c][test_idx] for c in CLASS_NAMES}

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    hist = compute_epoch_curves(
        X_train_s, X_test_s, y_ovr_train, y_ovr_test, y_mc_train, y_mc_test,
        epochs=args.epochs, seed=args.seed,
    )
    raw_probs, _, _ = predict_ovr_proba(bundle["scaler"], bundle["models"], X_test)

    p1 = plots_dir / "training_curves_over_epochs.png"
    p2 = plots_dir / "confusion_matrix_and_metrics.png"
    p3 = plots_dir / "ovr_roc_curves.png"
    p4 = plots_dir / "feature_weights.png"

    plot_epoch_curves(hist, p1)
    plot_cm_and_metrics(metrics, p2)
    plot_roc_curves(raw_probs, y_ovr_test, p3)
    plot_feature_weights(weights, feature_names, p4)

    print("=== Epoch Snapshots (SGD Log-Loss OvR Training) ===")
    print(f"{'Epoch':>5s} | {'Train Loss':>10s} | {'Test Loss':>9s} | {'Train Acc':>9s} | {'Test Acc':>8s} | {'Test F1':>8s}")
    print("-" * 64)
    for idx in [0, 4, 9, 19, 39, 59, 79, args.epochs - 1]:
        print(
            f"{hist['epoch'][idx]:5d} | "
            f"{hist['train_loss'][idx]:10.4f} | "
            f"{hist['test_loss'][idx]:9.4f} | "
            f"{hist['train_acc'][idx]:8.2f}% | "
            f"{hist['test_acc'][idx]:7.2f}% | "
            f"{hist['test_f1'][idx]:7.2f}%"
        )

    print("\n=== Per-Class Test Metrics (Saved L-BFGS OvR Models) ===")
    rep = metrics["classification_report"]
    print(f"{'Class':6s} | {'Precision':>9s} | {'Recall':>8s} | {'F1-Score':>8s} | {'Support':>7s}")
    print("-" * 50)
    for c in CLASS_NAMES:
        r = rep[c]
        print(f"{c:6s} | {r['precision']*100:8.2f}% | {r['recall']*100:7.2f}% | {r['f1-score']*100:7.2f}% | {int(r['support']):7d}")

    print("\nGenerated plots:")
    for p in (p1, p2, p3, p4):
        print(f"  {p}")


if __name__ == "__main__":
    main()
