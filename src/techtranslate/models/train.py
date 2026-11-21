"""Training entrypoint for the document complexity estimator (intended for VT ARC)."""

from __future__ import annotations

import argparse
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train TechTranslate complexity estimator.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/complexity_model.yaml"),
        help="Path to complexity model YAML config.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    raise NotImplementedError(
        f"Training pipeline not yet implemented. Loaded config path: {args.config}"
    )


if __name__ == "__main__":
    main()
