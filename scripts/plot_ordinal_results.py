#!/usr/bin/env python3
"""Generate evaluation plots for the Proportional Odds Ordinal Logistic Regression model.

Outputs (under checkpoints/complexity_model/plots/):
  1. ordinal_training_curves.png              -- Train/Test Ordinal Loss, Accuracy %, Macro-F1 % over epochs
  2. ordinal_confusion_matrix_and_metrics.png -- Held-out Test Confusion Matrix + Precision/Recall/F1
  3. ordinal_score_distribution.png           -- Latent complexity score z = w^T x vs learned thresholds
  4. ordinal_roc_and_weights.png              -- Per-class ROC Curves (AUC) + Shared 10-Feature Weights
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import expit
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from techtranslate.models.predict import load_model_bundle  # noqa: E402
from techtranslate.models.train import CLASS_NAMES, load_arrays  # noqa: E402


def compute_ordinal_epoch_curves(
    X_tr_s: np.ndarray,
    X_te_s: np.ndarray,
    y_tr: np.ndarray,
    y_te: np.ndarray,
    epochs: int = 120,
    lr: float = 0.08,
    C: float = 1.0,
) -> dict[str, list[float]]:
    """Run batch gradient descent on the Proportional Odds objective to record smooth epoch curves."""
    n_tr, d = X_tr_s.shape
    w = np.zeros(d, dtype=np.float64)
    t0 = -0.5
    delta = 0.0  # t1 = t0 + exp(delta)
    reg = 1.0 / (C * n_tr)

    hist: dict[str, list[float]] = {
        "epoch": [],
        "train_loss": [],
        "test_loss": [],
        "train_acc": [],
        "test_acc": [],
        "train_f1": [],
        "test_f1": [],
    }

    def forward(X: np.ndarray, w_: np.ndarray, t0_: float, delta_: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        t1_ = t0_ + np.exp(delta_)
        z = X @ w_
        c0 = expit(t0_ - z)
        c1 = expit(t1_ - z)
        p0 = np.clip(c0, 1e-12, 1.0)
        p1 = np.clip(c1 - c0, 1e-12, 1.0)
        p2 = np.clip(1.0 - c1, 1e-12, 1.0)
        probs = np.column_stack([p0, p1, p2])
        probs = probs / probs.sum(axis=1, keepdims=True)
        return probs, c0, c1

    for ep in range(1, epochs + 1):
        # Forward + numerical/analytic gradient step on train split
        probs_tr, c0, c1 = forward(X_tr_s, w, t0, delta)
        probs_te, _, _ = forward(X_te_s, w, t0, delta)

        tr_loss = float(-np.mean(np.log(np.clip(probs_tr[np.arange(n_tr), y_tr], 1e-12, 1.0))))
        te_loss = float(-np.mean(np.log(np.clip(probs_te[np.arange(len(y_te)), y_te], 1e-12, 1.0))))

        tr_preds = np.argmax(probs_tr, axis=1)
        te_preds = np.argmax(probs_te, axis=1)

        hist["epoch"].append(ep)
        hist["train_loss"].append(tr_loss)
        hist["test_loss"].append(te_loss)
        hist["train_acc"].append(100.0 * float(accuracy_score(y_tr, tr_preds)))
        hist["test_acc"].append(100.0 * float(accuracy_score(y_te, te_preds)))
        hist["train_f1"].append(100.0 * float(f1_score(y_tr, tr_preds, average="macro")))
        hist["test_f1"].append(100.0 * float(f1_score(y_te, te_preds, average="macro")))

        # Exact analytic gradient of mean NLL + L2 regularization
        dc0_dt0 = c0 * (1.0 - c0)
        dc1_dt1 = c1 * (1.0 - c1)
        p_y = np.clip(probs_tr[np.arange(n_tr), y_tr], 1e-12, 1.0)

        # d(-log p_y) / d(z), d(t0), d(t1)
        dL_dc0 = np.where(y_tr == 0, -1.0 / p_y, np.where(y_tr == 1, 1.0 / p_y, 0.0)) / n_tr
        dL_dc1 = np.where(y_tr == 1, -1.0 / p_y, np.where(y_tr == 2, 1.0 / p_y, 0.0)) / n_tr

        dL_dt0_raw = dL_dc0 * dc0_dt0
        dL_dt1_raw = dL_dc1 * dc1_dt1
        dL_dz = -(dL_dt0_raw + dL_dt1_raw)

        grad_w = X_tr_s.T @ dL_dz + reg * w
        grad_t0 = float(np.sum(dL_dt0_raw + dL_dt1_raw))
        grad_delta = float(np.sum(dL_dt1_raw) * np.exp(delta))

        w -= lr * grad_w
        t0 -= lr * grad_t0
        delta -= lr * grad_delta

    return hist


def plot_training_curves(hist: dict[str, list[float]], out_path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5), dpi=150)
    ep = hist["epoch"]

    ax1.plot(ep, hist["train_loss"], label="Train Ordinal Log-Loss", color="#2563eb", lw=2.2)
    ax1.plot(ep, hist["test_loss"], label="Test Ordinal Log-Loss", color="#dc2626", lw=2.2, linestyle="--")
    ax1.set_title("Ordinal Logistic Regression Loss Over Epochs", fontsize=12, fontweight="bold")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Mean Negative Log-Likelihood")
    ax1.grid(alpha=0.3)
    ax1.legend()

    ax2.plot(ep, hist["train_acc"], label="Train Accuracy (%)", color="#2563eb", lw=2.2)
    ax2.plot(ep, hist["test_acc"], label="Test Accuracy (%)", color="#dc2626", lw=2.2)
    ax2.plot(ep, hist["test_f1"], label="Test Macro-F1 (%)", color="#16a34a", lw=2.2, linestyle="--")
    ax2.set_title("Ordinal Accuracy & Macro-F1 Over Epochs", fontsize=12, fontweight="bold")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Score (%)")
    ax2.set_ylim(50, 100)
    ax2.grid(alpha=0.3)
    ax2.legend(loc="lower right")

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_cm_and_metrics(metrics: dict, out_path: Path) -> None:
    cm = np.array(metrics["confusion_matrix"], dtype=int)
    cm_pct = cm / np.clip(cm.sum(axis=1, keepdims=True), 1, None) * 100.0
    rep = metrics["classification_report"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5), dpi=150)

    im = ax1.imshow(cm, cmap="Blues")
    ax1.set_xticks(range(3))
    ax1.set_yticks(range(3))
    ax1.set_xticklabels(CLASS_NAMES)
    ax1.set_yticklabels(CLASS_NAMES)
    ax1.set_xlabel("Predicted Label")
    ax1.set_ylabel("True Label")
    ax1.set_title(
        f"Ordinal Held-Out Test Confusion Matrix (n={metrics['test_samples']})\n"
        f"Accuracy: {metrics['test_accuracy']*100:.2f}% | Macro-F1: {metrics['test_macro_f1']*100:.2f}%",
        fontsize=11,
        fontweight="bold",
    )
    thresh = cm.max() / 2.0
    for i in range(3):
        for j in range(3):
            color = "white" if cm[i, j] > thresh else "black"
            ax1.text(
                j, i, f"{cm[i, j]}\n({cm_pct[i, j]:.1f}%)",
                ha="center", va="center", color=color, fontsize=10, fontweight="bold",
            )
    fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04)

    x = np.arange(3)
    w = 0.25
    prec = [rep[c]["precision"] * 100 for c in CLASS_NAMES]
    rec = [rep[c]["recall"] * 100 for c in CLASS_NAMES]
    f1s = [rep[c]["f1-score"] * 100 for c in CLASS_NAMES]

    b1 = ax2.bar(x - w, prec, w, label="Precision", color="#3b82f6")
    b2 = ax2.bar(x, rec, w, label="Recall", color="#f59e0b")
    b3 = ax2.bar(x + w, f1s, w, label="F1-Score", color="#10b981")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.5)

    ax2.set_xticks(x)
    ax2.set_xticklabels(CLASS_NAMES)
    ax2.set_ylim(0, 112)
    ax2.set_ylabel("Score (%)")
    ax2.set_title("Per-Class Precision, Recall & F1-Score (Ordinal)", fontsize=11, fontweight="bold")
    ax2.grid(axis="y", alpha=0.3)
    ax2.legend(loc="lower right")

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_score_distribution(
    z_test: np.ndarray,
    y_test: np.ndarray,
    thresholds: np.ndarray,
    out_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(10, 5), dpi=150)
    colors = {0: ("LOW", "#2563eb"), 1: ("MED", "#f59e0b"), 2: ("HIGH", "#dc2626")}
    bins = np.linspace(float(z_test.min()) - 0.5, float(z_test.max()) + 0.5, 32)

    for cls_idx, (name, col) in colors.items():
        ax.hist(z_test[y_test == cls_idx], bins=bins, alpha=0.60, color=col, label=f"True {name}", edgecolor="white")

    ax.axvline(thresholds[0], color="#1e3a8a", linestyle="--", lw=2.2, label=f"θ₁ (LOW | MED) = {thresholds[0]:.2f}")
    ax.axvline(thresholds[1], color="#991b1b", linestyle="--", lw=2.2, label=f"θ₂ (MED | HIGH) = {thresholds[1]:.2f}")

    ax.set_xlabel("Learned Continuous Complexity Score  z = wᵀx")
    ax.set_ylabel("Paragraph Count (Test Set)")
    ax.set_title("Ordinal Complexity Score Separation & Learned Thresholds (Test Set)", fontsize=12, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_roc_and_weights(
    test_probs: np.ndarray,
    y_ovr_test: dict[str, np.ndarray],
    weights_map: dict[str, float],
    feature_names: list[str],
    out_path: Path,
) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5), dpi=150)
    colors = {"LOW": "#2563eb", "MED": "#f59e0b", "HIGH": "#dc2626"}

    for i, c in enumerate(CLASS_NAMES):
        fpr, tpr, _ = roc_curve(y_ovr_test[c], test_probs[:, i])
        auc = roc_auc_score(y_ovr_test[c], test_probs[:, i])
        ax1.plot(fpr, tpr, lw=2.2, color=colors[c], label=f"{c} vs. Rest (AUC = {auc:.3f})")
    ax1.plot([0, 1], [0, 1], linestyle="--", color="gray", lw=1.2)
    ax1.set_xlabel("False Positive Rate")
    ax1.set_ylabel("True Positive Rate")
    ax1.set_title("Ordinal ROC Curves (Held-Out Test Set)", fontsize=12, fontweight="bold")
    ax1.grid(alpha=0.3)
    ax1.legend(loc="lower right")

    vals = [weights_map[f] for f in feature_names]
    order = np.argsort(vals)
    sorted_names = [feature_names[i] for i in order]
    sorted_vals = [vals[i] for i in order]
    bar_colors = ["#dc2626" if v >= 0 else "#2563eb" for v in sorted_vals]

    ax2.barh(sorted_names, sorted_vals, color=bar_colors)
    ax2.axvline(0, color="black", lw=0.9)
    ax2.set_xlabel("Shared Standardized Weight (+ → Higher Complexity)")
    ax2.set_title("Ordinal Shared Feature Weights", fontsize=12, fontweight="bold")
    ax2.grid(axis="x", alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def main() -> None:
    arrays_dir = REPO_ROOT / "data/processed/arrays"
    ckpt_dir = REPO_ROOT / "checkpoints/complexity_model"
    plots_dir = ckpt_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    X, y_ovr, y_mc, feature_names = load_arrays(arrays_dir)
    metrics = json.loads((ckpt_dir / "metrics.json").read_text(encoding="utf-8"))
    weights = json.loads((ckpt_dir / "weights.json").read_text(encoding="utf-8"))
    bundle = load_model_bundle(ckpt_dir / "ordinal_logreg_bundle.joblib")

    idx = np.arange(len(y_mc))
    tr_idx, te_idx = train_test_split(idx, test_size=0.2, stratify=y_mc, random_state=42)
    X_tr, X_te = X[tr_idx], X[te_idx]
    y_tr, y_te = y_mc[tr_idx], y_mc[te_idx]
    y_ovr_te = {c: y_ovr[c][te_idx] for c in CLASS_NAMES}

    sc = StandardScaler()
    X_tr_s = sc.fit_transform(X_tr)
    X_te_s = sc.transform(X_te)

    hist = compute_ordinal_epoch_curves(X_tr_s, X_te_s, y_tr, y_te, epochs=120, lr=0.15, C=1.0)

    model = bundle["model"]
    X_te_bundle_s = bundle["scaler"].transform(X_te)
    test_probs = model.predict_proba(X_te_bundle_s)
    z_test = model.decision_function(X_te_bundle_s)

    p1 = plots_dir / "ordinal_training_curves.png"
    p2 = plots_dir / "ordinal_confusion_matrix_and_metrics.png"
    p3 = plots_dir / "ordinal_score_distribution.png"
    p4 = plots_dir / "ordinal_roc_and_weights.png"

    plot_training_curves(hist, p1)
    plot_cm_and_metrics(metrics, p2)
    plot_score_distribution(z_test, y_te, model.thresholds_, p3)
    plot_roc_and_weights(test_probs, y_ovr_te, weights["shared_weights"], feature_names, p4)

    print("=== Ordinal Gradient Descent Epoch Snapshots ===")
    print(f"{'Epoch':>5s} | {'Train Loss':>10s} | {'Test Loss':>9s} | {'Train Acc':>9s} | {'Test Acc':>8s} | {'Test F1':>8s}")
    print("-" * 64)
    for i in [0, 9, 19, 39, 59, 89, 119]:
        print(
            f"{hist['epoch'][i]:5d} | "
            f"{hist['train_loss'][i]:10.4f} | "
            f"{hist['test_loss'][i]:9.4f} | "
            f"{hist['train_acc'][i]:8.2f}% | "
            f"{hist['test_acc'][i]:7.2f}% | "
            f"{hist['test_f1'][i]:7.2f}%"
        )

    print("\n=== Per-Class Test Metrics (Saved BFGS Ordinal Model) ===")
    rep = metrics["classification_report"]
    print(f"{'Class':6s} | {'Precision':>9s} | {'Recall':>8s} | {'F1-Score':>8s} | {'ROC-AUC':>7s} | {'Support':>7s}")
    print("-" * 60)
    for c in CLASS_NAMES:
        r = rep[c]
        auc = metrics["per_class_roc_auc"][c]
        print(
            f"{c:6s} | {r['precision']*100:8.2f}% | {r['recall']*100:7.2f}% | "
            f"{r['f1-score']*100:7.2f}% | {auc:7.3f} | {int(r['support']):7d}"
        )

    print("\nGenerated Ordinal plots:")
    for p in (p1, p2, p3, p4):
        print(f"  {p}")


if __name__ == "__main__":
    main()
