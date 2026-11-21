#!/usr/bin/env python3
"""CLI entrypoint for downloading raw complex technical documents.

Reads source definitions and rate limits from configs/data_sources.yaml.
See docs/data_acquisition.md for full details on each source.
"""

from __future__ import annotations

import argparse
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download raw technical documents for TechTranslate.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/data_sources.yaml"),
        help="Path to data sources configuration YAML.",
    )
    parser.add_argument(
        "--source",
        choices=["all", "nasa_ntrs", "ietf_rfcs", "arxiv", "software_docs"],
        default="all",
        help="Which document source to fetch.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print planned downloads without writing files.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    print(f"Configured source={args.source} using {args.config} (dry_run={args.dry_run})")
    print("See docs/data_acquisition.md for API snippets and implement source fetchers in src/techtranslate/ingestion/downloader.py.")


if __name__ == "__main__":
    main()
