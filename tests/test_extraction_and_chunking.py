"""Unit tests for document extraction, cleaning, section chunking, and CSV export."""

from __future__ import annotations

import csv
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from techtranslate.ingestion.chunker import chunk_document, split_into_raw_sections  # noqa: E402
from techtranslate.ingestion.pdf_extractor import (  # noqa: E402
    clean_extracted_text,
    extract_document,
    filter_pages,
)
from techtranslate.ingestion.quality_filter import (  # noqa: E402
    build_word_shingles,
    evaluate_document_quality,
    is_english_text,
    jaccard_similarity,
)


class ExtractionAndChunkingTests(unittest.TestCase):
    def test_clean_extracted_text_strips_rfc_and_toc_noise(self) -> None:
        raw = (
            "RFC 8446                          TLS 1.3                     August 2018\n"
            "1. Introduction ........... 4\n"
            "This protocol provides authentication and confidentiality.\n"
            "Rescorla                     Standards Track                    [Page 1]\n"
        )
        cleaned = clean_extracted_text(raw, file_type="txt")
        self.assertNotIn("[Page 1]", cleaned)
        self.assertNotIn("RFC 8446", cleaned)
        self.assertNotIn("...........", cleaned)
        self.assertIn("authentication and confidentiality", cleaned)

    def test_split_numbered_sections_and_strip_references(self) -> None:
        text = (
            "1. System Overview\n"
            + ("The spacecraft telemetry bus exchanges packets over SpaceWire. " * 25)
            + "\n\n2.1 Electrical Interface\n"
            + ("All differential LVDS pairs MUST maintain 100-ohm impedance. " * 25)
            + "\n\n3. References\n"
            + "[1] NASA-STD-7009.\n[2] CCSDS 133.0-B-2.\n"
        )
        sections = split_into_raw_sections(text, file_type="pdf", strip_references=True)
        headings = [h for h, _ in sections]
        self.assertEqual(headings, ["1. System Overview", "2.1 Electrical Interface"])

    def test_chunk_document_keeps_each_section_as_one_chunk_by_default(self) -> None:
        sec1 = "The spacecraft telemetry bus exchanges packets over SpaceWire interfaces. " * 25
        sec2 = "Distributed consensus protocols ensure fault tolerance across replicas. " * 80
        text = f"1. Overview\n{sec1}\n\n2. Architecture\n{sec2}\n"
        chunks = chunk_document(
            doc_id="icd_doc",
            text=text,
            source="nasa_ntrs",
            category="icds_and_specs",
            doc_title="ICD Doc",
            url="https://example.com",
            file_type="pdf",
        )
        self.assertEqual(len(chunks), 2)
        self.assertEqual(chunks[0].section_heading, "1. Overview")
        self.assertEqual(chunks[1].section_heading, "2. Architecture")
        self.assertGreater(chunks[1].word_count, 500)

    def test_chunk_document_splits_oversized_sections_when_max_words_set(self) -> None:
        para = "Distributed consensus protocols ensure fault tolerance across replicas. " * 20
        text = f"# Architecture\n\n{para}\n\n{para}\n\n{para}\n"
        chunks = chunk_document(
            doc_id="k8s_arch",
            text=text,
            source="software_docs:kubernetes",
            category="software_docs",
            doc_title="Architecture",
            url="https://example.com",
            file_type="md",
            min_chunk_words=50,
            max_chunk_words=200,
        )
        self.assertGreaterEqual(len(chunks), 2)
        self.assertTrue(all(ch.word_count <= 220 for ch in chunks))
        self.assertTrue(chunks[0].section_heading.startswith("Architecture (Part 1)"))

    def test_extract_markdown_strips_frontmatter_and_quality_check(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            md_file = Path(tmp) / "pods.md"
            md_file.write_text(
                "---\ntitle: Pods\nweight: 10\n---\n\n# Pods\n\n"
                + ("A Pod is the smallest deployable unit of computing in Kubernetes. " * 40),
                encoding="utf-8",
            )
            doc = extract_document(md_file, doc_id="k8s_pods")
            self.assertNotIn("weight: 10", doc.text)
            self.assertIn("# Pods", doc.text)
            report = evaluate_document_quality(doc.text)
            self.assertTrue(report.passed)

    def test_scanned_pdf_flagged_by_quality_filter(self) -> None:
        report = evaluate_document_quality("word " * 400, chars_per_page=35.0, min_chars_per_page=100.0)
        self.assertFalse(report.passed)
        self.assertTrue(any("likely_scanned_pdf" in r for r in report.reasons))

    def test_filter_pages_drops_scanned_and_low_alpha_pages(self) -> None:
        good_page = "The telemetry interface defines packet framing and error detection rules. " * 4
        scanned_page = "Fig 1."
        hex_table_page = "0x4A 0xFF 0x10 0x00 12345 67890 0xAB 0xCD " * 15
        kept, dropped_scanned, dropped_alpha = filter_pages(
            [good_page, scanned_page, hex_table_page],
            min_chars_per_page=100,
            min_page_alpha_ratio=0.65,
        )
        self.assertEqual(len(kept), 1)
        self.assertEqual(dropped_scanned, 1)
        self.assertEqual(dropped_alpha, 1)

    def test_english_language_filter_and_near_duplicate_detection(self) -> None:
        en_text = (
            "The system architecture separates the control plane from the data plane "
            "so that each component can be scaled independently for fault tolerance. "
        ) * 5
        es_text = (
            "La arquitectura del sistema separa el plano de control del plano de datos "
            "para que cada componente pueda escalarse independientemente. "
        ) * 5
        self.assertTrue(is_english_text(en_text))
        self.assertFalse(is_english_text(es_text))

        s1 = build_word_shingles(en_text)
        s2 = build_word_shingles(en_text + " Additional sentence at the end.")
        self.assertGreaterEqual(jaccard_similarity(s1, s2), 0.80)


if __name__ == "__main__":
    unittest.main()
