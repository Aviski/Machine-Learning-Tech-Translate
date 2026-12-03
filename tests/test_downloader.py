"""Unit tests for raw technical document downloaders."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from techtranslate.ingestion.downloader import (  # noqa: E402
    build_ssl_context,
    download_arxiv,
    download_ietf_rfcs,
    download_nasa_ntrs,
    download_software_docs,
    load_manifest_ids,
    run_download_pipeline,
)

FAKE_PDF = b"%PDF-1.7\n1 0 obj\n<< /Type /Catalog >>\nendobj\n%%EOF\n"
FAKE_ARXIV_ATOM = b"""<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <entry>
    <id>http://arxiv.org/abs/2601.12345v1</id>
    <title>Distributed Consensus Under
      Byzantine Faults</title>
    <link title="pdf" href="http://arxiv.org/pdf/2601.12345v1" rel="related" type="application/pdf"/>
  </entry>
</feed>
"""


class DownloaderTests(unittest.TestCase):
    def test_download_nasa_ntrs_and_idempotency(self) -> None:
        search_payload = json.dumps(
            {
                "results": [
                    {
                        "id": 20150010976,
                        "title": "Flight Telemetry Interface Control Document",
                        "distribution": "PUBLIC",
                        "downloads": [
                            {"links": {"pdf": "/api/citations/20150010976/downloads/20150010976.pdf"}}
                        ],
                    },
                    {
                        "id": 999999,
                        "title": "Restricted Internal Doc",
                        "distribution": "RESTRICTED",
                        "downloads": [{"links": {"pdf": "/api/citations/999999/downloads/r.pdf"}}],
                    },
                ]
            }
        ).encode("utf-8")

        def fake_fetch(url: str, **kwargs: object) -> bytes:
            if "citations/search" in url:
                return search_payload
            return FAKE_PDF

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = root / "manifest.jsonl"
            seen: set[str] = set()

            with patch("techtranslate.ingestion.downloader.fetch_bytes", side_effect=fake_fetch), patch(
                "techtranslate.ingestion.downloader.time.sleep"
            ):
                stats1 = download_nasa_ntrs(
                    queries=["Interface Control Document"],
                    output_dir=root,
                    manifest_path=manifest,
                    seen_ids=seen,
                    max_results_per_query=5,
                )
                self.assertEqual(stats1.downloaded, 1)
                self.assertEqual(stats1.failed, 0)
                self.assertTrue((root / "icds_and_specs" / "nasa_ntrs" / "nasa_20150010976.pdf").exists())
                self.assertEqual(load_manifest_ids(manifest), {"nasa_20150010976"})

                # Second run should skip existing file
                stats2 = download_nasa_ntrs(
                    queries=["Interface Control Document"],
                    output_dir=root,
                    manifest_path=manifest,
                    seen_ids=seen,
                    max_results_per_query=5,
                )
                self.assertEqual(stats2.downloaded, 0)
                self.assertEqual(stats2.skipped, 1)

    def test_download_ietf_rfcs(self) -> None:
        def fake_fetch(url: str, **kwargs: object) -> bytes:
            if url.endswith(".pdf"):
                return FAKE_PDF
            return b"RFC 8446: The Transport Layer Security (TLS) Protocol Version 1.3\n"

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = root / "manifest.jsonl"
            seen: set[str] = set()

            with patch("techtranslate.ingestion.downloader.fetch_bytes", side_effect=fake_fetch), patch(
                "techtranslate.ingestion.downloader.time.sleep"
            ):
                stats = download_ietf_rfcs(
                    rfc_numbers=[8446],
                    output_dir=root,
                    manifest_path=manifest,
                    seen_ids=seen,
                    formats=["pdf", "txt"],
                )

            self.assertEqual(stats.downloaded, 2)
            self.assertEqual(stats.failed, 0)
            self.assertEqual(load_manifest_ids(manifest), {"ietf_rfc8446_pdf", "ietf_rfc8446_txt"})

    def test_download_arxiv(self) -> None:
        def fake_fetch(url: str, **kwargs: object) -> bytes:
            if "export.arxiv.org" in url:
                return FAKE_ARXIV_ATOM
            return FAKE_PDF

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = root / "manifest.jsonl"
            seen: set[str] = set()

            with patch("techtranslate.ingestion.downloader.fetch_bytes", side_effect=fake_fetch), patch(
                "techtranslate.ingestion.downloader.time.sleep"
            ):
                stats = download_arxiv(
                    categories=["cs.DC"],
                    output_dir=root,
                    manifest_path=manifest,
                    seen_ids=seen,
                    max_results_per_category=1,
                )

            self.assertEqual(stats.downloaded, 1)
            self.assertEqual(stats.failed, 0)
            pdf_file = root / "research_papers" / "arxiv" / "2601.12345v1.pdf"
            self.assertTrue(pdf_file.exists())
            entry = json.loads(manifest.read_text(encoding="utf-8").strip())
            self.assertEqual(entry["title"], "Distributed Consensus Under Byzantine Faults")

    def test_download_software_docs_indexing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = root / "manifest.jsonl"
            seen: set[str] = set()

            repo_dir = root / "software_docs" / "sample-docs"
            (repo_dir / ".git").mkdir(parents=True)
            docs_dir = repo_dir / "docs"
            docs_dir.mkdir(parents=True)
            (docs_dir / "architecture.md").write_text("A" * 1500, encoding="utf-8")
            (docs_dir / "tiny.md").write_text("too short", encoding="utf-8")
            (docs_dir / "_index.md").write_text("B" * 1500, encoding="utf-8")

            with patch("techtranslate.ingestion.downloader.subprocess.run"):
                stats = download_software_docs(
                    repos=[
                        {
                            "name": "sample-docs",
                            "url": "https://example.com/sample.git",
                            "sparse_path": "docs",
                        }
                    ],
                    output_dir=root,
                    manifest_path=manifest,
                    seen_ids=seen,
                    max_files_per_repo=10,
                    min_file_bytes=1000,
                )

            self.assertEqual(stats.downloaded, 1)
            self.assertEqual(load_manifest_ids(manifest), {"softdoc_sample-docs__docs__architecture.md"})

    def test_dry_run_pipeline_plans_without_writing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            config = {
                "output_dir": str(Path(tmp) / "raw"),
                "manifest_path": str(Path(tmp) / "raw" / "manifest.jsonl"),
                "sources": {
                    "nasa_ntrs": {"enabled": True, "queries": ["ICD"], "max_results_per_query": 10},
                    "ietf_rfcs": {"enabled": True, "rfc_numbers": [7540, 8446], "formats": ["pdf", "txt"]},
                    "arxiv": {"enabled": True, "categories": ["cs.SE"], "max_results_per_category": 10},
                    "software_docs": {
                        "enabled": True,
                        "max_files_per_repo": 10,
                        "repos": [{"name": "r", "url": "https://example.com/r.git", "sparse_path": "docs"}],
                    },
                },
            }
            summary = run_download_pipeline(config, limit=3, dry_run=True)
            self.assertEqual(summary["nasa_ntrs"].planned, 3)
            self.assertEqual(summary["ietf_rfcs"].planned, 4)  # 2 RFCs * 2 formats
            self.assertEqual(summary["arxiv"].planned, 3)
            self.assertEqual(summary["software_docs"].planned, 3)
            self.assertFalse((Path(tmp) / "raw" / "manifest.jsonl").exists())

    def test_build_ssl_context_loads_verified_certs(self) -> None:
        build_ssl_context.cache_clear()
        ctx = build_ssl_context()
        self.assertTrue(ctx.check_hostname)
        self.assertGreater(ctx.cert_store_stats().get("x509_ca", 0), 0)


if __name__ == "__main__":
    unittest.main()
