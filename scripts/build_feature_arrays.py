#!/usr/bin/env python3
"""Build NumPy feature and label arrays from data/processed/cleaned_data.csv.

Outputs (under data/processed/arrays/ by default):
  - X.npy              : float64 array of shape (N, 10)
  - y_low.npy          : int64 binary array of shape (N,) -- 1 if LOW else 0
  - y_med.npy          : int64 binary array of shape (N,) -- 1 if MED else 0
  - y_high.npy         : int64 binary array of shape (N,) -- 1 if HIGH else 0
  - y_multiclass.npy   : int64 array of shape (N,) -- 0=LOW, 1=MED, 2=HIGH
  - feature_names.json : ordered feature names, class mapping, and dataset metadata

Also writes a human-readable diagnostic table to data/processed/features_table.csv
(which includes chunk_id, raw word_count, sentence_count, all 10 model features, and Label).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

# Ensure src/ is importable when running as a standalone script
REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from techtranslate.features.complexity_features import (  # noqa: E402
    FEATURE_NAMES,
    INT_TO_LABEL,
    LABEL_TO_INT,
    extract_basic_features,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract complexity features into NumPy arrays.")
    parser.add_argument(
        "--input-csv",
        type=Path,
        default=REPO_ROOT / "data/processed/cleaned_data.csv",
        help="Path to labeled paragraphs CSV.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "data/processed/arrays",
        help="Directory where .npy arrays and feature_names.json will be written.",
    )
    parser.add_argument(
        "--table-csv",
        type=Path,
        default=REPO_ROOT / "data/processed/features_table.csv",
        help="Path for the human-readable diagnostic features CSV.",
    )
    return parser.parse_args()


def build_arrays(
    input_csv: Path,
    output_dir: Path,
    table_csv: Path,
) -> dict[str, np.ndarray]:
    """Read labeled CSV, extract 10 features per paragraph, validate, and save arrays."""
    vectors: list[np.ndarray] = []
    labels_int: list[int] = []
    table_rows: list[dict[str, object]] = []

    with input_csv.open("r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        try:
            text_idx = header.index("section_text")
            chunk_idx = header.index("chunk_id")
            source_idx = header.index("source")
            label_idx = header.index("Label")
        except ValueError as exc:
            raise ValueError(f"Expected columns missing in {input_csv}: {exc}") from exc

        for row_num, row in enumerate(reader, start=2):
            if not row or not any(cell.strip() for cell in row):
                continue
            label_str = row[label_idx].strip().upper()
            if label_str not in LABEL_TO_INT:
                raise ValueError(f"Invalid label {label_str!r} on line {row_num} of {input_csv}")
            text = row[text_idx].strip()
            if not text:
                raise ValueError(f"Empty section_text on line {row_num} of {input_csv}")

            feats = extract_basic_features(text)
            vec = feats.to_vector()
            if not np.all(np.isfinite(vec)):
                raise ValueError(f"Non-finite feature value on line {row_num}: {vec}")

            vectors.append(vec)
            labels_int.append(LABEL_TO_INT[label_str])
            table_rows.append(
                {
                    "row_index": len(vectors) - 1,
                    "chunk_id": row[chunk_idx],
                    "source": row[source_idx],
                    **feats.to_dict(),
                    "Label": label_str,
                }
            )

    X = np.vstack(vectors).astype(np.float64)
    y_multiclass = np.array(labels_int, dtype=np.int64)
    y_low = (y_multiclass == LABEL_TO_INT["LOW"]).astype(np.int64)
    y_med = (y_multiclass == LABEL_TO_INT["MED"]).astype(np.int64)
    y_high = (y_multiclass == LABEL_TO_INT["HIGH"]).astype(np.int64)

    # Sanity invariants
    assert X.shape == (len(vectors), len(FEATURE_NAMES))
    assert np.all(np.isfinite(X)), "X contains NaN or Inf"
    assert np.all((y_low + y_med + y_high) == 1), "OvR binary labels do not partition cleanly"

    output_dir.mkdir(parents=True, exist_ok=True)
    np.save(output_dir / "X.npy", X)
    np.save(output_dir / "y_low.npy", y_low)
    np.save(output_dir / "y_med.npy", y_med)
    np.save(output_dir / "y_high.npy", y_high)
    np.save(output_dir / "y_multiclass.npy", y_multiclass)

    metadata = {
        "num_samples": int(X.shape[0]),
        "num_features": int(X.shape[1]),
        "feature_names": list(FEATURE_NAMES),
        "label_to_int": LABEL_TO_INT,
        "int_to_label": {str(k): v for k, v in INT_TO_LABEL.items()},
        "class_counts": {
            "LOW": int(y_low.sum()),
            "MED": int(y_med.sum()),
            "HIGH": int(y_high.sum()),
        },
        "source_csv": str(input_csv),
    }
    with (output_dir / "feature_names.json").open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    table_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(table_rows[0].keys())
    with table_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(table_rows)

    return {
        "X": X,
        "y_low": y_low,
        "y_med": y_med,
        "y_high": y_high,
        "y_multiclass": y_multiclass,
    }


def print_summary(arrays: dict[str, np.ndarray], output_dir: Path, table_csv: Path) -> None:
    X = arrays["X"]
    y_mc = arrays["y_multiclass"]
    print(f"Saved arrays to {output_dir}:")
    for name in ("X", "y_low", "y_med", "y_high", "y_multiclass"):
        arr = arrays[name]
        print(f"  {name:14s}: shape={arr.shape}, dtype={arr.dtype}")
    print(f"Saved diagnostic table to {table_csv}\n")

    print(f"{'Feature':24s} | {'LOW mean':>10s} | {'MED mean':>10s} | {'HIGH mean':>10s}")
    print("-" * 64)
    for col_idx, feat_name in enumerate(FEATURE_NAMES):
        low_m = X[y_mc == 0, col_idx].mean()
        med_m = X[y_mc == 1, col_idx].mean()
        high_m = X[y_mc == 2, col_idx].mean()
        print(f"{feat_name:24s} | {low_m:10.3f} | {med_m:10.3f} | {high_m:10.3f}")


def main() -> None:
    args = parse_args()
    arrays = build_arrays(args.input_csv, args.output_dir, args.table_csv)
    print_summary(arrays, args.output_dir, args.table_csv)


if __name__ == "__main__":
    main()
