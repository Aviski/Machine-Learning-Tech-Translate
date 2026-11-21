"""Programmatic downloaders for raw complex technical documents.

Supports NASA NTRS (ICDs & systems specs), IETF RFCs, arXiv CS/engineering papers,
and software documentation repositories as configured in configs/data_sources.yaml.
See docs/data_acquisition.md for detailed usage and rate-limiting rules.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path


@dataclass
class DocumentRecord:
    """Metadata record written to data/raw/manifest.jsonl."""

    doc_id: str
    source: str
    category: str
    title: str
    url: str
    license: str
    file_path: str
    file_type: str
    sha256: str
    fetched_at: str
    domain_tags: list[str]


def compute_sha256(file_path: Path) -> str:
    """Compute SHA-256 hex digest for deduplication and integrity checks."""
    digest = hashlib.sha256()
    with file_path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(8192), b""):
            digest.update(chunk)
    return digest.hexdigest()


def append_manifest(manifest_path: Path, record: DocumentRecord) -> None:
    """Append a single document metadata record to a JSONL manifest."""
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(asdict(record)) + "\n")


def utc_now_iso() -> str:
    """Return an ISO-8601 UTC timestamp."""
    return datetime.now(timezone.utc).isoformat()
