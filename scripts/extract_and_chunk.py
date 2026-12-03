#!/usr/bin/env python3
"""Extract, filter (docs/data_acquisition.md Section 4), chunk, and export CSVs.

Implements every item in docs/data_acquisition.md Section 4:
  1. PyMuPDF extraction with >= 100 chars/page scanned-PDF check (doc & page level)
  2. Length bounds: 300–40,000 words (long ICDs/specs chunked by section heading,
     or strictly rejected with --strict-max-words)
  3. Alpha-character ratio >= 0.65 (per page, per document, and per section chunk)
  4. English language filter (en)
  5. Exact (SHA-256) and near-duplicate (5-gram Jaccard >= 0.80) deduplication
  6. Boilerplate stripping (repeated headers/footers, page numbers, TOC, references)

Outputs in data/extracted/:
  - chunks_for_google_sheets.csv  (Google Sheets-ready CSV, one row per section)
  - documents_summary.csv         (per-document quality, page-filter & dedup report)
  - chunks.jsonl                  (section chunks for ML feature extraction / LLM)
  - documents.jsonl               (cleaned full documents)
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from techtranslate.ingestion.chunker import SectionChunk, chunk_document  # noqa: E402
from techtranslate.ingestion.pdf_extractor import extract_document  # noqa: E402
from techtranslate.ingestion.quality_filter import (  # noqa: E402
    build_word_shingles,
    compute_text_sha256,
    evaluate_chunk_quality,
    evaluate_document_quality,
    jaccard_similarity,
)

LOGGER = logging.getLogger(__name__)
SHEETS_MAX_CELL_CHARS = 45000


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract with PyMuPDF, apply Section 4 quality checklist, section-chunk, and export CSV."
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=REPO_ROOT / "data" / "raw" / "manifest.jsonl",
        help="Path to raw manifest JSONL.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "data" / "extracted",
        help="Directory for extracted JSONL and Google Sheets CSV exports.",
    )
    parser.add_argument(
        "--min-chars-per-page",
        type=int,
        default=100,
        help="Minimum extracted characters per PDF page (default: 100).",
    )
    parser.add_argument(
        "--min-alpha-ratio",
        type=float,
        default=0.65,
        help="Minimum alphabetic character ratio per page/doc/chunk (default: 0.65).",
    )
    parser.add_argument(
        "--near-dup-threshold",
        type=float,
        default=0.80,
        help="5-gram Jaccard threshold for dropping near-duplicate docs (default: 0.80).",
    )
    parser.add_argument(
        "--strict-max-words",
        action="store_true",
        help="Reject documents > 40,000 words instead of chunking them by section heading.",
    )
    parser.add_argument(
        "--min-section-words",
        type=int,
        default=30,
        help="Drop stub/empty sections shorter than this many words (default: 30).",
    )
    parser.add_argument(
        "--max-chunk-words",
        type=int,
        default=None,
        help="Optional word cap to sub-split huge sections (default: None = keep entire section in one chunk).",
    )
    parser.add_argument(
        "--max-chunks-per-doc",
        type=int,
        default=None,
        help="Optional cap on sections exported per document.",
    )
    parser.add_argument(
        "--keep-references",
        action="store_true",
        help="Keep References/Bibliography sections instead of stripping them.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable debug logging.",
    )
    return parser.parse_args()


def load_manifest(manifest_path: Path) -> list[dict[str, Any]]:
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Manifest not found at {manifest_path}. Run scripts/download_docs.py first."
        )
    entries: list[dict[str, Any]] = []
    with manifest_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                entries.append(json.loads(line))
    return entries


def _resolve_doc_path(file_path_str: str) -> Path:
    path = Path(file_path_str)
    return path if path.is_absolute() else REPO_ROOT / path


def export_chunks_for_google_sheets(chunks: list[SectionChunk], csv_path: Path) -> None:
    """Export clean section chunks to a UTF-8-SIG CSV ready for Google Sheets."""
    fieldnames = [
        "chunk_id",
        "doc_id",
        "source",
        "category",
        "doc_title",
        "file_type",
        "section_index",
        "section_heading",
        "word_count",
        "alpha_ratio",
        "acronym_count",
        "acronym_density",
        "fk_grade",
        "preview_text",
        "section_text",
        "source_url",
        "assigned_to",
        "complexity_rating_1_to_5",
        "include_in_gold_eval",
        "notes",
    ]

    with csv_path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for ch in chunks:
            preview = " ".join(ch.text.split())[:300]
            if len(ch.text) > 300:
                preview += "..."
            writer.writerow(
                {
                    "chunk_id": ch.chunk_id,
                    "doc_id": ch.doc_id,
                    "source": ch.source,
                    "category": ch.category,
                    "doc_title": ch.doc_title,
                    "file_type": ch.file_type,
                    "section_index": ch.section_index,
                    "section_heading": ch.section_heading,
                    "word_count": ch.word_count,
                    "alpha_ratio": ch.alpha_ratio,
                    "acronym_count": ch.acronym_count,
                    "acronym_density": ch.acronym_density,
                    "fk_grade": "" if ch.fk_grade is None else ch.fk_grade,
                    "preview_text": preview,
                    "section_text": ch.text[:SHEETS_MAX_CELL_CHARS],
                    "source_url": ch.url,
                    "assigned_to": "",
                    "complexity_rating_1_to_5": "",
                    "include_in_gold_eval": "",
                    "notes": "",
                }
            )


def export_documents_summary(rows: list[dict[str, Any]], csv_path: Path) -> None:
    """Export per-document Section 4 quality & deduplication report to CSV."""
    fieldnames = [
        "doc_id",
        "source",
        "category",
        "doc_title",
        "file_type",
        "num_pages",
        "pages_kept",
        "pages_dropped_scanned",
        "pages_dropped_low_alpha",
        "chars_per_page",
        "word_count",
        "alpha_ratio",
        "is_english",
        "status",
        "num_chunks",
        "reasons",
        "source_url",
    ]
    with csv_path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def main() -> None:
    args = parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s: %(message)s",
    )

    entries = load_manifest(args.manifest)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    docs_jsonl = args.output_dir / "documents.jsonl"
    chunks_jsonl = args.output_dir / "chunks.jsonl"
    sheets_csv = args.output_dir / "chunks_for_google_sheets.csv"
    summary_csv = args.output_dir / "documents_summary.csv"

    all_chunks: list[SectionChunk] = []
    summary_rows: list[dict[str, Any]] = []

    seen_file_hashes: dict[str, str] = {}
    seen_text_hashes: dict[str, str] = {}
    seen_shingles: list[tuple[str, frozenset[tuple[str, ...]]]] = []

    passed_docs = 0
    rejected_docs = 0
    deduped_docs = 0
    failed_docs = 0

    with docs_jsonl.open("w", encoding="utf-8") as doc_fh, chunks_jsonl.open(
        "w", encoding="utf-8"
    ) as chunk_fh:
        for entry in entries:
            doc_id = str(entry["doc_id"])
            source = str(entry.get("source", "unknown"))
            category = str(entry.get("category", "unknown"))
            title = str(entry.get("title", doc_id))
            url = str(entry.get("url", ""))
            file_sha256 = str(entry.get("sha256", ""))
            file_path = _resolve_doc_path(str(entry["file_path"]))

            # Checklist #5a: Exact file SHA-256 deduplication
            if file_sha256 and file_sha256 in seen_file_hashes:
                dup_of = seen_file_hashes[file_sha256]
                deduped_docs += 1
                LOGGER.info("Deduplicated %s (exact SHA-256 match with %s)", doc_id, dup_of)
                summary_rows.append(
                    {
                        "doc_id": doc_id,
                        "source": source,
                        "category": category,
                        "doc_title": title,
                        "file_type": entry.get("file_type", ""),
                        "num_pages": 0,
                        "pages_kept": 0,
                        "pages_dropped_scanned": 0,
                        "pages_dropped_low_alpha": 0,
                        "chars_per_page": 0.0,
                        "word_count": 0,
                        "alpha_ratio": 0.0,
                        "is_english": "",
                        "status": "duplicate",
                        "num_chunks": 0,
                        "reasons": f"exact_sha256_duplicate_of:{dup_of}",
                        "source_url": url,
                    }
                )
                continue

            if not file_path.exists():
                LOGGER.warning("Missing file for %s: %s", doc_id, file_path)
                failed_docs += 1
                summary_rows.append(
                    {
                        "doc_id": doc_id,
                        "source": source,
                        "category": category,
                        "doc_title": title,
                        "file_type": entry.get("file_type", ""),
                        "num_pages": 0,
                        "pages_kept": 0,
                        "pages_dropped_scanned": 0,
                        "pages_dropped_low_alpha": 0,
                        "chars_per_page": 0.0,
                        "word_count": 0,
                        "alpha_ratio": 0.0,
                        "is_english": "",
                        "status": "missing_file",
                        "num_chunks": 0,
                        "reasons": "file_not_found",
                        "source_url": url,
                    }
                )
                continue

            try:
                extracted = extract_document(
                    file_path,
                    doc_id=doc_id,
                    min_chars_per_page=args.min_chars_per_page,
                    min_page_alpha_ratio=args.min_alpha_ratio,
                )
            except Exception as exc:
                LOGGER.error("Failed to extract %s (%s): %s", doc_id, file_path.name, exc)
                failed_docs += 1
                summary_rows.append(
                    {
                        "doc_id": doc_id,
                        "source": source,
                        "category": category,
                        "doc_title": title,
                        "file_type": entry.get("file_type", ""),
                        "num_pages": 0,
                        "pages_kept": 0,
                        "pages_dropped_scanned": 0,
                        "pages_dropped_low_alpha": 0,
                        "chars_per_page": 0.0,
                        "word_count": 0,
                        "alpha_ratio": 0.0,
                        "is_english": "",
                        "status": "extract_error",
                        "num_chunks": 0,
                        "reasons": str(exc),
                        "source_url": url,
                    }
                )
                continue

            # Checklist #1–#4: Scanned PDF, length bounds, alpha ratio, English language
            doc_quality = evaluate_document_quality(
                extracted.text,
                min_words=300,
                max_words=40000,
                allow_chunking_long_docs=not args.strict_max_words,
                min_alpha_ratio=args.min_alpha_ratio,
                chars_per_page=extracted.chars_per_page if extracted.file_type == "pdf" else None,
                min_chars_per_page=float(args.min_chars_per_page),
                require_english=True,
            )

            if not doc_quality.passed:
                rejected_docs += 1
                LOGGER.info("Filtered out %s: %s", doc_id, "; ".join(doc_quality.reasons))
                summary_rows.append(
                    {
                        "doc_id": doc_id,
                        "source": source,
                        "category": category,
                        "doc_title": title,
                        "file_type": extracted.file_type,
                        "num_pages": extracted.num_pages,
                        "pages_kept": extracted.pages_kept,
                        "pages_dropped_scanned": extracted.pages_dropped_scanned,
                        "pages_dropped_low_alpha": extracted.pages_dropped_low_alpha,
                        "chars_per_page": round(extracted.chars_per_page, 1),
                        "word_count": doc_quality.word_count,
                        "alpha_ratio": round(doc_quality.alpha_ratio, 3),
                        "is_english": doc_quality.is_english,
                        "status": "rejected",
                        "num_chunks": 0,
                        "reasons": "; ".join(doc_quality.reasons),
                        "source_url": url,
                    }
                )
                continue

            # Checklist #5b: Exact text hash + near-duplicate 5-gram Jaccard check
            text_sha = compute_text_sha256(extracted.text)
            dup_reason: str | None = None
            if text_sha in seen_text_hashes:
                dup_reason = f"exact_text_duplicate_of:{seen_text_hashes[text_sha]}"
            else:
                shingles = build_word_shingles(extracted.text)
                for prev_id, prev_shingles in seen_shingles:
                    sim = jaccard_similarity(shingles, prev_shingles)
                    if sim >= args.near_dup_threshold:
                        dup_reason = f"near_duplicate_of:{prev_id} (jaccard={sim:.2f})"
                        break

            if dup_reason is not None:
                deduped_docs += 1
                LOGGER.info("Deduplicated %s: %s", doc_id, dup_reason)
                summary_rows.append(
                    {
                        "doc_id": doc_id,
                        "source": source,
                        "category": category,
                        "doc_title": title,
                        "file_type": extracted.file_type,
                        "num_pages": extracted.num_pages,
                        "pages_kept": extracted.pages_kept,
                        "pages_dropped_scanned": extracted.pages_dropped_scanned,
                        "pages_dropped_low_alpha": extracted.pages_dropped_low_alpha,
                        "chars_per_page": round(extracted.chars_per_page, 1),
                        "word_count": doc_quality.word_count,
                        "alpha_ratio": round(doc_quality.alpha_ratio, 3),
                        "is_english": doc_quality.is_english,
                        "status": "duplicate",
                        "num_chunks": 0,
                        "reasons": dup_reason,
                        "source_url": url,
                    }
                )
                continue

            if file_sha256:
                seen_file_hashes[file_sha256] = doc_id
            seen_text_hashes[text_sha] = doc_id
            seen_shingles.append((doc_id, build_word_shingles(extracted.text)))

            passed_docs += 1
            doc_record = {
                "doc_id": doc_id,
                "source": source,
                "category": category,
                "doc_title": title,
                "url": url,
                "file_type": extracted.file_type,
                "num_pages": extracted.num_pages,
                "pages_kept": extracted.pages_kept,
                "pages_dropped_scanned": extracted.pages_dropped_scanned,
                "pages_dropped_low_alpha": extracted.pages_dropped_low_alpha,
                "chars_per_page": round(extracted.chars_per_page, 1),
                "word_count": doc_quality.word_count,
                "alpha_ratio": round(doc_quality.alpha_ratio, 3),
                "is_english": doc_quality.is_english,
                "text": extracted.text,
            }
            doc_fh.write(json.dumps(doc_record) + "\n")

            raw_chunks = chunk_document(
                doc_id=doc_id,
                text=extracted.text,
                source=source,
                category=category,
                doc_title=title,
                url=url,
                file_type=extracted.file_type,
                min_chunk_words=args.min_section_words,
                max_chunk_words=args.max_chunk_words,
                merge_small_sections=False,
                strip_references=not args.keep_references,
            )

            kept_chunks: list[SectionChunk] = []
            for ch in raw_chunks:
                ch_quality = evaluate_chunk_quality(
                    ch.text,
                    min_words=args.min_section_words,
                    max_words=(args.max_chunk_words + 200) if args.max_chunk_words else None,
                    min_alpha_ratio=args.min_alpha_ratio,
                    require_english=True,
                )
                if ch_quality.passed:
                    kept_chunks.append(ch)
                if args.max_chunks_per_doc and len(kept_chunks) >= args.max_chunks_per_doc:
                    break

            for ch in kept_chunks:
                chunk_fh.write(json.dumps(asdict(ch)) + "\n")
                all_chunks.append(ch)

            note = "long_doc_chunked_by_section" if doc_quality.exceeds_max_words else ""
            summary_rows.append(
                {
                    "doc_id": doc_id,
                    "source": source,
                    "category": category,
                    "doc_title": title,
                    "file_type": extracted.file_type,
                    "num_pages": extracted.num_pages,
                    "pages_kept": extracted.pages_kept,
                    "pages_dropped_scanned": extracted.pages_dropped_scanned,
                    "pages_dropped_low_alpha": extracted.pages_dropped_low_alpha,
                    "chars_per_page": round(extracted.chars_per_page, 1),
                    "word_count": doc_quality.word_count,
                    "alpha_ratio": round(doc_quality.alpha_ratio, 3),
                    "is_english": doc_quality.is_english,
                    "status": "passed",
                    "num_chunks": len(kept_chunks),
                    "reasons": note,
                    "source_url": url,
                }
            )

    export_chunks_for_google_sheets(all_chunks, sheets_csv)
    export_documents_summary(summary_rows, summary_csv)

    print("\nExtraction & Section-Chunking Summary (Section 4 Checklist)")
    print("-" * 64)
    print(f"Total manifest documents : {len(entries)}")
    print(f"Passed quality filter    : {passed_docs}")
    print(f"Deduplicated (exact/near): {deduped_docs}")
    print(f"Rejected (quality checks): {rejected_docs}")
    print(f"Extraction errors/missing: {failed_docs}")
    print(f"Clean section chunks     : {len(all_chunks)}")
    print("-" * 64)
    print(f"Google Sheets CSV        : {sheets_csv}")
    print(f"Document summary CSV     : {summary_csv}")
    print(f"Chunks JSONL             : {chunks_jsonl}")


if __name__ == "__main__":
    main()
