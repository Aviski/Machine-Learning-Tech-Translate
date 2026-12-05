#!/usr/bin/env python3
"""Compare 4 Logistic Regression formulations on data/processed/arrays/:
  1. One-vs-Rest (3 binary models) -- baseline
  2. Multinomial Softmax (1 joint model)
  3. Ordinal Cumulative (2 binary models: y>LOW and y>MED, Frank & Hall)
  4. Ordinal Proportional Odds (1 shared weight vector w + 2 ordered thresholds theta1 < theta2)

Saves comparison plot to checkpoints/complexity_model/plots/model_comparison.png.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from techtranslate.models.train import CLASS_NAMES, fit_ovr_models, load_arrays, predict_ovr_proba  # noqa: E402


class ProportionalOddsLogistic:
    """Cumulative-link Proportional Odds Ordinal Logistic Regression for K=3 ordered classes.

    Models:
      P(y <= 0 | x) = sigmoid(theta_0 - w^T x)
      P(y <= 1 | x) = sigmoid(theta_1 - w^T x),  with theta_1 = theta_0 + exp(delta) > theta_0
      P(y <= 2 | x) = 1
    """

    def __init__(self, C: float = 1.0) -> None:
        self.C = C
        self.coef_: np.ndarray | None = None
        self.thresholds_: np.ndarray | None = None

    def _unpack(self, params: np.ndarray) -> tuple[np.ndarray, float, float]:
        w = params[:-2]
        t0 = params[-2]
        t1 = t0 + np.exp(params[-1])  # enforces t1 > t0 strictly
        return w, float(t0), float(t1)

    def _probs_from_params(self, params: np.ndarray, X: np.ndarray) -> np.ndarray:
        w, t0, t1 = self._unpack(params)
        z = X @ w
        c0 = expit(t0 - z)
        c1 = expit(t1 - z)
        p0 = c0
        p1 = np.clip(c1 - c0, 1e-12, 1.0)
        p2 = np.clip(1.0 - c1, 1e-12, 1.0)
        probs = np.column_stack([p0, p1, p2])
        return probs / probs.sum(axis=1, keepdims=True)

    def fit(self, X: np.ndarray, y: np.ndarray) -> ProportionalOddsLogistic:
        d = X.shape[1]
        init = np.zeros(d + 2, dtype=np.float64)
        init[-2] = -0.5
        init[-1] = 0.0  # t1 = t0 + exp(0) = +0.5

        reg = 0.5 / self.C

        def loss_fn(params: np.ndarray) -> float:
            probs = self._probs_from_params(params, X)
            nll = -np.sum(np.log(np.clip(probs[np.arange(len(y)), y], 1e-12, 1.0)))
            w = params[:-2]
            return float(nll + reg * np.dot(w, w))

        res = minimize(loss_fn, init, method="BFGS")
        w, t0, t1 = self._unpack(res.x)
        self.coef_ = w
        self.thresholds_ = np.array([t0, t1], dtype=np.float64)
        self._params = res.x
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self._probs_from_params(self._params, X)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.argmax(self.predict_proba(X), axis=1)


class CumulativeTwoModelOrdinal:
    """Frank & Hall 2-model ordinal classifier: Model 1 (y > LOW), Model 2 (y > MED)."""

    def __init__(self, C: float = 1.0, seed: int = 42) -> None:
        self.C = C
        self.seed = seed
        self.m_gt_low: LogisticRegression | None = None
        self.m_gt_med: LogisticRegression | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> CumulativeTwoModelOrdinal:
        self.m_gt_low = LogisticRegression(C=self.C, max_iter=1000, random_state=self.seed)
        self.m_gt_med = LogisticRegression(C=self.C, max_iter=1000, random_state=self.seed)
        self.m_gt_low.fit(X, (y > 0).astype(int))
        self.m_gt_med.fit(X, (y > 1).astype(int))
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        assert self.m_gt_low is not None and self.m_gt_med is not None
        p_gt_low = self.m_gt_low.predict_proba(X)[:, 1]
        p_gt_med = self.m_gt_med.predict_proba(X)[:, 1]
        p_low = np.clip(1.0 - p_gt_low, 0.0, 1.0)
        p_med = np.clip(p_gt_low - p_gt_med, 0.0, 1.0)
        p_high = np.clip(p_gt_med, 0.0, 1.0)
        probs = np.column_stack([p_low, p_med, p_high])
        return probs / np.clip(probs.sum(axis=1, keepdims=True), 1e-12, None)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.argmax(self.predict_proba(X), axis=1)


def evaluate_all(arrays_dir: Path, plots_dir: Path, C: float = 1.0, seed: int = 42) -> None:
    X, y_ovr, y_mc, feature_names = load_arrays(arrays_dir)

    idx = np.arange(len(y_mc))
    tr_idx, te_idx = train_test_split(idx, test_size=0.2, stratify=y_mc, random_state=seed)
    X_tr, X_te = X[tr_idx], X[te_idx]
    y_tr, y_te = y_mc[tr_idx], y_mc[te_idx]
    y_ovr_tr = {c: y_ovr[c][tr_idx] for c in CLASS_NAMES}

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    model_names = [
        "OvR (3 binary)",
        "Multinomial Softmax",
        "Ordinal (2-model)",
        "Ordinal (Prop. Odds)",
    ]

    cv_acc = {m: [] for m in model_names}
    cv_f1 = {m: [] for m in model_names}

    for f_tr, f_va in skf.split(X_tr, y_tr):
        sc = StandardScaler()
        X_f_tr = sc.fit_transform(X_tr[f_tr])
        X_f_va = sc.transform(X_tr[f_va])
        y_f_tr, y_f_va = y_tr[f_tr], y_tr[f_va]

        # 1. OvR
        sc_ovr, ovr_m = fit_ovr_models(X_tr[f_tr], {c: y_ovr_tr[c][f_tr] for c in CLASS_NAMES}, C=C, seed=seed)
        _, _, p1 = predict_ovr_proba(sc_ovr, ovr_m, X_tr[f_va])
        cv_acc[model_names[0]].append(accuracy_score(y_f_va, p1))
        cv_f1[model_names[0]].append(f1_score(y_f_va, p1, average="macro"))

        # 2. Multinomial
        m2 = LogisticRegression(C=C, max_iter=1000, random_state=seed).fit(X_f_tr, y_f_tr)
        p2 = m2.predict(X_f_va)
        cv_acc[model_names[1]].append(accuracy_score(y_f_va, p2))
        cv_f1[model_names[1]].append(f1_score(y_f_va, p2, average="macro"))

        # 3. Ordinal 2-model
        m3 = CumulativeTwoModelOrdinal(C=C, seed=seed).fit(X_f_tr, y_f_tr)
        p3 = m3.predict(X_f_va)
        cv_acc[model_names[2]].append(accuracy_score(y_f_va, p3))
        cv_f1[model_names[2]].append(f1_score(y_f_va, p3, average="macro"))

        # 4. Ordinal Proportional Odds
        m4 = ProportionalOddsLogistic(C=C).fit(X_f_tr, y_f_tr)
        p4 = m4.predict(X_f_va)
        cv_acc[model_names[3]].append(accuracy_score(y_f_va, p4))
        cv_f1[model_names[3]].append(f1_score(y_f_va, p4, average="macro"))

    # Held-out test evaluation
    sc_full = StandardScaler()
    X_tr_s = sc_full.fit_transform(X_tr)
    X_te_s = sc_full.transform(X_te)

    sc_ovr, ovr_models = fit_ovr_models(X_tr, y_ovr_tr, C=C, seed=seed)
    _, _, pred_ovr = predict_ovr_proba(sc_ovr, ovr_models, X_te)
    pred_multi = LogisticRegression(C=C, max_iter=1000, random_state=seed).fit(X_tr_s, y_tr).predict(X_te_s)
    pred_ord2 = CumulativeTwoModelOrdinal(C=C, seed=seed).fit(X_tr_s, y_tr).predict(X_te_s)
    po_model = ProportionalOddsLogistic(C=C).fit(X_tr_s, y_tr)
    pred_po = po_model.predict(X_te_s)

    preds_map = {
        model_names[0]: pred_ovr,
        model_names[1]: pred_multi,
        model_names[2]: pred_ord2,
        model_names[3]: pred_po,
    }

    print(f"{'Model':22s} | {'5-Fold CV Acc':>13s} | {'Test Acc':>8s} | {'Test F1':>8s} | {'LOW F1':>7s} | {'MED F1':>7s} | {'HIGH F1':>7s}")
    print("-" * 89)
    summary_rows = []
    for name in model_names:
        pr = preds_map[name]
        rep = classification_report(y_te, pr, target_names=list(CLASS_NAMES), output_dict=True)
        row = {
            "name": name,
            "cv_acc": float(np.mean(cv_acc[name])) * 100,
            "test_acc": float(accuracy_score(y_te, pr)) * 100,
            "test_f1": float(f1_score(y_te, pr, average="macro")) * 100,
            "low_f1": rep["LOW"]["f1-score"] * 100,
            "med_f1": rep["MED"]["f1-score"] * 100,
            "high_f1": rep["HIGH"]["f1-score"] * 100,
        }
        summary_rows.append(row)
        print(
            f"{name:22s} | {row['cv_acc']:12.2f}% | {row['test_acc']:7.2f}% | "
            f"{row['test_f1']:7.2f}% | {row['low_f1']:6.2f}% | {row['med_f1']:6.2f}% | {row['high_f1']:6.2f}%"
        )

    print("\n=== Confusion Matrices on Held-Out Test Set (n=101) ===")
    for name in model_names:
        cm = confusion_matrix(y_te, preds_map[name])
        print(f"\n{name}:")
        for c, r in zip(CLASS_NAMES, cm, strict=True):
            print(f"  True {c:4s}: {r.tolist()}")

    print("\n=== Single Shared Weight Vector (Proportional Odds Ordinal) ===")
    print(f"  Thresholds: theta_1 (LOW|MED) = {po_model.thresholds_[0]:+.3f}, theta_2 (MED|HIGH) = {po_model.thresholds_[1]:+.3f}")
    for fname, w in zip(feature_names, po_model.coef_, strict=True):
        print(f"  {fname:24s}: {w:+.3f}")

    # Save side-by-side comparison chart
    plots_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10.5, 5.2), dpi=150)
    x = np.arange(len(model_names))
    w_bar = 0.25
    b1 = ax.bar(x - w_bar, [r["cv_acc"] for r in summary_rows], w_bar, label="5-Fold CV Acc", color="#64748b")
    b2 = ax.bar(x, [r["test_acc"] for r in summary_rows], w_bar, label="Test Accuracy", color="#2563eb")
    b3 = ax.bar(x + w_bar, [r["med_f1"] for r in summary_rows], w_bar, label="Test MED F1", color="#f59e0b")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.8, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.5)

    ax.set_xticks(x)
    ax.set_xticklabels(model_names)
    ax.set_ylim(60, 102)
    ax.set_ylabel("Score (%)")
    ax.set_title("OvR Baseline vs. Multinomial & Ordinal Logistic Regression", fontsize=12, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="lower right")
    fig.tight_layout()
    out_plot = plots_dir / "model_comparison.png"
    fig.savefig(out_plot)
    plt.close(fig)
    print(f"\nSaved comparison plot to: {out_plot}")


if __name__ == "__main__":
    evaluate_all(
        REPO_ROOT / "data/processed/arrays",
        REPO_ROOT / "checkpoints/complexity_model/plots",
    )
