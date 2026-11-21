#!/usr/bin/env python3
"""CLI entrypoint for downloading raw complex technical documents.

Reads source definitions and rate limits from configs/data_sources.yaml
(or built-in starter defaults if PyYAML is not yet installed).
See docs/data_acquisition.md for full details on each source.

Examples:
    # Preview planned downloads without writing files
    python3 scripts/download_docs.py --dry-run

    # Pull a fast starter corpus (5 items per query/category/repo)
    python3 scripts/download_docs.py --limit 5

    # Pull only NASA NTRS ICDs and IETF RFCs
    python3 scripts/download_docs.py --source nasa_ntrs ietf_rfcs --limit 10
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

# Allow running directly from repo root before `pip install -e .`
REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from techtranslate.ingestion.downloader import DownloadStats, run_download_pipeline  # noqa: E402

BUILTIN_STARTER_CONFIG: dict[str, Any] = {
    "output_dir": "data/raw",
    "manifest_path": "data/raw/manifest.jsonl",
    "rate_limits": {
        "nasa_ntrs_delay_sec": 1.0,
        "arxiv_delay_sec": 3.1,
        "ietf_delay_sec": 0.5,
        "default_user_agent": "TechTranslate-CS4824/0.1 (Virginia Tech ML Research)",
    },
    "sources": {
        "nasa_ntrs": {
            "enabled": True,
            "category": "icds_and_specs",
            "queries": [
                "Interface Control Document",
                "System Requirements Specification",
                "Software Design Document",
            ],
            "max_results_per_query": 25,
        },
        "ietf_rfcs": {
            "enabled": True,
            "category": "icds_and_specs",
            "rfc_numbers": [7540, 8446, 9000, 6749, 4271, 793, 9110, 8259],
            "formats": ["pdf", "txt"],
        },
        "arxiv": {
            "enabled": True,
            "category": "research_papers",
            "categories": ["cs.SE", "cs.DC", "cs.OS", "cs.AR", "eess.SP"],
            "max_results_per_category": 20,
        },
        "software_docs": {
            "enabled": True,
            "category": "software_docs",
            "max_files_per_repo": 25,
            "min_file_bytes": 1000,
            "include_extensions": [".md", ".rst"],
            "repos": [
                {
                    "name": "python-peps",
                    "url": "https://github.com/python/peps.git",
                    "sparse_path": "peps",
                    "license": "CC0-1.0",
                    "domain_tags": ["python", "design_spec", "software_docs"],
                },
                {
                    "name": "kubernetes-concepts",
                    "url": "https://github.com/kubernetes/website.git",
                    "sparse_path": "content/en/docs/concepts",
                    "license": "CC-BY-4.0",
                    "domain_tags": ["kubernetes", "distributed_systems", "software_docs"],
                },
            ],
        },
    },
}


def load_config(config_path: Path) -> dict[str, Any]:
    """Load YAML or JSON configuration, falling back cleanly if PyYAML isn't installed."""
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    if config_path.suffix.lower() == ".json":
        return json.loads(config_path.read_text(encoding="utf-8"))

    try:
        import yaml
    except ImportError:
        logging.warning(
            "PyYAML is not installed; using built-in starter defaults instead of %s. "
            "Run `pip install -r requirements.txt` to read custom YAML configs.",
            config_path,
        )
        return BUILTIN_STARTER_CONFIG

    loaded = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise ValueError(f"Expected mapping in config file: {config_path}")
    return loaded


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download raw complex technical documents for TechTranslate."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "configs" / "data_sources.yaml",
        help="Path to data sources configuration YAML/JSON.",
    )
    parser.add_argument(
        "--source",
        nargs="+",
        choices=["all", "nasa_ntrs", "ietf_rfcs", "arxiv", "software_docs"],
        default=["all"],
        help="One or more document sources to fetch (default: all).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Override max items per query/category/repo (e.g., --limit 5 for a quick starter pull).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview planned downloads without making network calls or writing files.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable debug-level logging.",
    )
    return parser.parse_args()


def _print_summary(summary: dict[str, DownloadStats], manifest_path: str, dry_run: bool) -> None:
    print("\nDownload Summary")
    print("-" * 62)
    if dry_run:
        print(f"{'Source':<18} {'Planned':>10}")
        print("-" * 62)
        total = 0
        for name, st in summary.items():
            print(f"{name:<18} {st.planned:>10}")
            total += st.planned
        print("-" * 62)
        print(f"{'TOTAL':<18} {total:>10}")
    else:
        print(f"{'Source':<18} {'Downloaded':>12} {'Skipped':>10} {'Failed':>10}")
        print("-" * 62)
        tot_dl = tot_sk = tot_fail = 0
        for name, st in summary.items():
            print(f"{name:<18} {st.downloaded:>12} {st.skipped:>10} {st.failed:>10}")
            tot_dl += st.downloaded
            tot_sk += st.skipped
            tot_fail += st.failed
        print("-" * 62)
        print(f"{'TOTAL':<18} {tot_dl:>12} {tot_sk:>10} {tot_fail:>10}")
        print(f"\nManifest: {manifest_path}")


def main() -> None:
    args = parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s: %(message)s",
    )

    if args.limit is not None and args.limit <= 0:
        raise SystemExit("--limit must be a positive integer.")

    config = load_config(args.config)
    summary = run_download_pipeline(
        config,
        selected_sources=args.source,
        limit=args.limit,
        dry_run=args.dry_run,
    )
    _print_summary(
        summary,
        manifest_path=str(config.get("manifest_path", "data/raw/manifest.jsonl")),
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
