"""Unit tests for complexity feature extraction and NumPy array generation."""

from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np

from scripts.build_feature_arrays import build_arrays
from techtranslate.features.complexity_features import (
    FEATURE_NAMES,
    extract_basic_features,
    split_sentences,
)


class TestComplexityFeatures(unittest.TestCase):
    def test_feature_vector_shape_and_finite(self) -> None:
        text = (
            "HTTP/2 provides an optimized transport for web traffic. "
            "It lets a client send multiple requests over one TCP connection."
        )
        feats = extract_basic_features(text)
        vec = feats.to_vector()
        self.assertEqual(vec.shape, (len(FEATURE_NAMES),))
        self.assertEqual(vec.shape, (10,))
        self.assertEqual(vec.dtype, np.float64)
        self.assertTrue(np.all(np.isfinite(vec)))
        self.assertNotIn("word_count", FEATURE_NAMES)

    def test_empty_text_is_safe(self) -> None:
        feats = extract_basic_features("")
        vec = feats.to_vector()
        self.assertEqual(feats.word_count, 0)
        self.assertEqual(feats.sentence_count, 0)
        self.assertEqual(vec.shape, (10,))
        self.assertTrue(np.all(vec == 0.0))

    def test_abbreviation_safe_sentence_splitting(self) -> None:
        text = "Use standard encodings (e.g. UTF-8 and ASCII) for portability. Avoid legacy formats."
        sents = split_sentences(text)
        self.assertEqual(len(sents), 2)

    def test_acronyms_math_and_rare_words_scale_with_complexity(self) -> None:
        simple = (
            "A web server listens for requests from browsers and sends back pages. "
            "Users click links to move from one page to another."
        )
        dense = (
            "A stabilizer quantum code [[n, k, d]] with commuting Pauli operators yields "
            "syndrome eigenvalues ±1 and achieves asymptotic convergence O(n^-1/2) under "
            "non-abelian isogeny homomorphisms with AEAD and QUIC."
        )
        f_low = extract_basic_features(simple)
        f_high = extract_basic_features(dense)

        self.assertEqual(f_low.math_symbol_count, 0)
        self.assertGreater(f_high.math_symbol_count, 0)
        self.assertGreater(f_high.acronym_count, f_low.acronym_count)
        self.assertGreater(f_high.rare_word_ratio, f_low.rare_word_ratio)
        self.assertGreater(f_high.flesch_kincaid_grade, f_low.flesch_kincaid_grade)
        self.assertLess(f_high.mean_zipf_frequency, f_low.mean_zipf_frequency)

    def test_build_arrays_ovr_invariants(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            sample_csv = tmp_dir / "sample.csv"
            out_dir = tmp_dir / "arrays"
            table_csv = tmp_dir / "features_table.csv"

            header = [
                "chunk_id", "doc_id", "source", "category", "doc_title",
                "file_type", "section_index", "section_heading", "section_text",
                "source_url", "", "", "", "", "Label",
            ]
            rows = [
                ["c1", "d1", "docs", "software_docs", "t1", "md", "1", "h1",
                 "Python lists store items in order. You can add or remove items anytime.",
                 "https://example.com/1", "", "", "", "", "LOW"],
                ["c2", "d2", "rfc", "icds_and_specs", "t2", "txt", "2", "h2",
                 "An endpoint MUST validate the TLS handshake transcript and reject invalid QUIC frames.",
                 "https://example.com/2", "", "", "", "", "MED"],
                ["c3", "d3", "arxiv", "research_papers", "t3", "html", "3", "h3",
                 "Stabilizer homology yields [[n, k, d]] logical qubits with O(2^n) syndrome decoding complexity.",
                 "https://example.com/3", "", "", "", "", "HIGH"],
            ]
            with sample_csv.open("w", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow(header)
                w.writerows(rows)

            arrays = build_arrays(sample_csv, out_dir, table_csv)
            self.assertEqual(arrays["X"].shape, (3, 10))
            np.testing.assert_array_equal(arrays["y_low"], np.array([1, 0, 0]))
            np.testing.assert_array_equal(arrays["y_med"], np.array([0, 1, 0]))
            np.testing.assert_array_equal(arrays["y_high"], np.array([0, 0, 1]))
            np.testing.assert_array_equal(arrays["y_multiclass"], np.array([0, 1, 2]))
            self.assertTrue((out_dir / "X.npy").exists())
            self.assertTrue((out_dir / "feature_names.json").exists())
            self.assertTrue(table_csv.exists())


if __name__ == "__main__":
    unittest.main()
