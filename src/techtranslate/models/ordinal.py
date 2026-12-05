"""Proportional Odds (Cumulative-Link) Ordinal Logistic Regression for ordered classes."""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit


class ProportionalOddsLogistic:
    """Proportional Odds Ordinal Logistic Regression for K=3 ordered classes (LOW < MED < HIGH).

    Models cumulative probabilities with a single shared weight vector w and ordered thresholds
    theta_0 < theta_1:
      P(y <= 0 | x) = sigmoid(theta_0 - w^T x)
      P(y <= 1 | x) = sigmoid(theta_1 - w^T x)
      P(y <= 2 | x) = 1
    """

    def __init__(self, C: float = 1.0) -> None:
        self.C = C
        self.coef_: np.ndarray | None = None
        self.thresholds_: np.ndarray | None = None
        self._params: np.ndarray | None = None

    @staticmethod
    def _unpack(params: np.ndarray) -> tuple[np.ndarray, float, float]:
        w = params[:-2]
        t0 = float(params[-2])
        t1 = float(t0 + np.exp(params[-1]))  # strictly enforces t1 > t0
        return w, t0, t1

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
        self.coef_ = w.copy()
        self.thresholds_ = np.array([t0, t1], dtype=np.float64)
        self._params = res.x.copy()
        return self

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        """Return the continuous latent complexity score z = X @ w."""
        if self.coef_ is None:
            raise RuntimeError("Model must be fitted before calling decision_function.")
        return X @ self.coef_

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self._params is None:
            raise RuntimeError("Model must be fitted before calling predict_proba.")
        return self._probs_from_params(self._params, X)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.argmax(self.predict_proba(X), axis=1)
