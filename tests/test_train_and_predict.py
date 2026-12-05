"""Unit tests for Ordinal and OvR Logistic Regression training and inference."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from techtranslate.features.complexity_features import FEATURE_NAMES
from techtranslate.models.predict import load_model_bundle, predict_from_vector, predict_paragraph
from techtranslate.models.train import CLASS_NAMES, train_and_evaluate


class TestTrainAndPredict(unittest.TestCase):
    def _write_synthetic_arrays(self, arrays_dir: Path) -> None:
        rng = np.random.default_rng(42)
        n_per_class = 30
        X = np.vstack(
            [
                rng.normal(loc=0.0, scale=0.5, size=(n_per_class, 10)),
                rng.normal(loc=3.0, scale=0.5, size=(n_per_class, 10)),
                rng.normal(loc=6.0, scale=0.5, size=(n_per_class, 10)),
            ]
        ).astype(np.float64)
        y_mc = np.array([0] * n_per_class + [1] * n_per_class + [2] * n_per_class, dtype=np.int64)
        np.save(arrays_dir / "X.npy", X)
        np.save(arrays_dir / "y_low.npy", (y_mc == 0).astype(np.int64))
        np.save(arrays_dir / "y_med.npy", (y_mc == 1).astype(np.int64))
        np.save(arrays_dir / "y_high.npy", (y_mc == 2).astype(np.int64))
        np.save(arrays_dir / "y_multiclass.npy", y_mc)
        (arrays_dir / "feature_names.json").write_text(
            json.dumps({"feature_names": list(FEATURE_NAMES)}),
            encoding="utf-8",
        )

    def test_train_save_and_predict_ordinal(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            arrays_dir = tmp_dir / "arrays"
            out_dir = tmp_dir / "ckpt"
            arrays_dir.mkdir()
            self._write_synthetic_arrays(arrays_dir)

            result = train_and_evaluate(
                arrays_dir=arrays_dir,
                output_dir=out_dir,
                model_type="ordinal",
                test_size=0.2,
                cv_folds=3,
                C=1.0,
                seed=42,
            )

            self.assertEqual(result.model_type, "ordinal")
            self.assertGreaterEqual(result.metrics["test_accuracy"], 0.90)
            self.assertTrue((out_dir / "ordinal_logreg_bundle.joblib").exists())
            self.assertLess(
                result.weights["thresholds"]["theta_1_low_med"],
                result.weights["thresholds"]["theta_2_med_high"],
            )

            bundle = load_model_bundle(out_dir / "ordinal_logreg_bundle.joblib")
            pred_low = predict_from_vector(np.zeros(10), bundle)
            pred_med = predict_from_vector(np.full(10, 3.0), bundle)
            pred_high = predict_from_vector(np.full(10, 6.0), bundle)
            self.assertEqual(pred_low.label, "LOW")
            self.assertEqual(pred_med.label, "MED")
            self.assertEqual(pred_high.label, "HIGH")
            self.assertIsNotNone(pred_med.latent_score)
            self.assertLess(pred_low.latent_score, pred_med.latent_score)
            self.assertLess(pred_med.latent_score, pred_high.latent_score)
            self.assertAlmostEqual(sum(pred_med.normalized_probabilities.values()), 1.0, places=6)

    def test_train_save_and_predict_ovr(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            arrays_dir = tmp_dir / "arrays"
            out_dir = tmp_dir / "ckpt"
            arrays_dir.mkdir()
            self._write_synthetic_arrays(arrays_dir)

            result = train_and_evaluate(
                arrays_dir=arrays_dir,
                output_dir=out_dir,
                model_type="ovr",
                test_size=0.2,
                cv_folds=3,
                C=1.0,
                seed=42,
            )
            self.assertEqual(set(result.model.keys()), set(CLASS_NAMES))
            self.assertTrue((out_dir / "ovr_logreg_bundle.joblib").exists())

    def test_predict_paragraph_on_real_checkpoint_if_present(self) -> None:
        ckpt = Path("checkpoints/complexity_model/ordinal_logreg_bundle.joblib")
        if not ckpt.exists():
            self.skipTest("Trained ordinal checkpoint not yet generated")
        pred = predict_paragraph(
            "A web browser sends an HTTP request to a server and displays the returned HTML page.",
            bundle_path=ckpt,
        )
        self.assertIn(pred.label, CLASS_NAMES)
        self.assertIsNotNone(pred.latent_score)
        self.assertGreaterEqual(pred.complexity_score, 0.0)
        self.assertLessEqual(pred.complexity_score, 1.0)


if __name__ == "__main__":
    unittest.main()
