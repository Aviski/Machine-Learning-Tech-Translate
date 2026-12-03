"""Programmatic downloaders for raw complex technical documents.

Supports NASA NTRS (ICDs & systems specs), IETF RFCs, arXiv CS/engineering papers,
and software documentation repositories as configured in configs/data_sources.yaml.
See docs/data_acquisition.md for detailed usage and rate-limiting rules.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import ssl
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any

LOGGER = logging.getLogger(__name__)

SYSTEM_CA_BUNDLES = (
    "/etc/ssl/cert.pem",
    "/etc/ssl/certs/ca-certificates.crt",
    "/etc/pki/tls/certs/ca-bundle.crt",
)

NASA_NTRS_SEARCH_URL = "https://ntrs.nasa.gov/api/citations/search"
NASA_NTRS_BASE_URL = "https://ntrs.nasa.gov"
IETF_RFC_BASE_URL = "https://www.rfc-editor.org/rfc"
ARXIV_API_URL = "https://export.arxiv.org/api/query"
ATOM_NS = {"atom": "http://www.w3.org/2005/Atom"}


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
    file_size_bytes: int
    fetched_at: str
    domain_tags: list[str]


@dataclass
class DownloadStats:
    """Per-source acquisition summary counts."""

    downloaded: int = 0
    skipped: int = 0
    failed: int = 0
    planned: int = 0


def compute_sha256(file_path: Path) -> str:
    """Compute SHA-256 hex digest for deduplication and integrity checks."""
    digest = hashlib.sha256()
    with file_path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(8192), b""):
            digest.update(chunk)
    return digest.hexdigest()


def utc_now_iso() -> str:
    """Return an ISO-8601 UTC timestamp."""
    return datetime.now(timezone.utc).isoformat()


def load_manifest_ids(manifest_path: Path) -> set[str]:
    """Load previously recorded doc_ids from an existing JSONL manifest."""
    if not manifest_path.exists():
        return set()
    ids: set[str] = set()
    with manifest_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
                if "doc_id" in entry:
                    ids.add(str(entry["doc_id"]))
            except json.JSONDecodeError:
                LOGGER.warning("Skipping malformed JSON line in %s", manifest_path)
    return ids


def append_manifest(manifest_path: Path, record: DocumentRecord) -> None:
    """Append a single document metadata record to a JSONL manifest."""
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(asdict(record)) + "\n")


@lru_cache(maxsize=1)
def build_ssl_context() -> ssl.SSLContext:
    """Build a verified SSL context, resolving macOS/Linux CA bundles if Python lacks one."""
    env_cafile = os.environ.get("SSL_CERT_FILE")
    if env_cafile and Path(env_cafile).is_file():
        return ssl.create_default_context(cafile=env_cafile)

    verify_paths = ssl.get_default_verify_paths()
    if verify_paths.cafile or verify_paths.capath:
        return ssl.create_default_context()

    try:
        import certifi  # type: ignore[import-untyped]

        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        pass

    for candidate in SYSTEM_CA_BUNDLES:
        if Path(candidate).is_file():
            LOGGER.debug("Using system CA bundle: %s", candidate)
            return ssl.create_default_context(cafile=candidate)

    return ssl.create_default_context()


def fetch_bytes(
    url: str,
    *,
    user_agent: str,
    timeout: int = 45,
    max_retries: int = 3,
    backoff_sec: float = 2.0,
) -> bytes:
    """Fetch raw bytes from a URL with retries on transient HTTP/network failures."""
    last_error: Exception | None = None
    ssl_context = build_ssl_context()
    for attempt in range(1, max_retries + 1):
        req = urllib.request.Request(url, headers={"User-Agent": user_agent})
        try:
            with urllib.request.urlopen(req, timeout=timeout, context=ssl_context) as resp:
                return resp.read()
        except urllib.error.HTTPError as exc:
            last_error = exc
            if exc.code in (429, 500, 502, 503, 504) and attempt < max_retries:
                sleep_for = backoff_sec * attempt
                LOGGER.warning(
                    "HTTP %s for %s (attempt %d/%d); retrying in %.1fs",
                    exc.code,
                    url,
                    attempt,
                    max_retries,
                    sleep_for,
                )
                time.sleep(sleep_for)
                continue
            raise
        except (urllib.error.URLError, TimeoutError) as exc:
            last_error = exc
            if attempt < max_retries:
                sleep_for = backoff_sec * attempt
                LOGGER.warning(
                    "Network error for %s (%s, attempt %d/%d); retrying in %.1fs",
                    url,
                    exc,
                    attempt,
                    max_retries,
                    sleep_for,
                )
                time.sleep(sleep_for)
                continue
            raise
    assert last_error is not None
    raise last_error


def _is_valid_pdf(content: bytes) -> bool:
    """Verify PDF magic bytes near the start of the payload."""
    return b"%PDF-" in content[:1024]


def _normalize_whitespace(text: str) -> str:
    return " ".join(text.split())


def download_nasa_ntrs(
    *,
    queries: list[str],
    output_dir: Path,
    manifest_path: Path,
    seen_ids: set[str],
    category: str = "icds_and_specs",
    max_results_per_query: int = 25,
    delay_sec: float = 1.0,
    user_agent: str = "TechTranslate-CS4824/0.1",
    dry_run: bool = False,
) -> DownloadStats:
    """Query NASA NTRS API for public-domain ICDs and engineering specifications."""
    stats = DownloadStats()
    target_dir = output_dir / category / "nasa_ntrs"

    for query in queries:
        if dry_run:
            LOGGER.info(
                "[DRY RUN] NASA NTRS: would query %r (up to %d docs) -> %s",
                query,
                max_results_per_query,
                target_dir,
            )
            stats.planned += max_results_per_query
            continue

        target_dir.mkdir(parents=True, exist_ok=True)
        fetched_for_query = 0
        page_from = 0
        page_size = min(25, max(max_results_per_query, 1))

        while fetched_for_query < max_results_per_query:
            params = urllib.parse.urlencode(
                {
                    "q": query,
                    "page.size": page_size,
                    "page.from": page_from,
                }
            )
            search_url = f"{NASA_NTRS_SEARCH_URL}?{params}"
            try:
                raw_json = fetch_bytes(search_url, user_agent=user_agent)
                payload = json.loads(raw_json.decode("utf-8"))
            except Exception as exc:
                LOGGER.error("NASA NTRS search failed for query %r: %s", query, exc)
                stats.failed += 1
                break

            results = payload.get("results", [])
            if not results:
                break

            for item in results:
                if fetched_for_query >= max_results_per_query:
                    break

                citation_id = item.get("id")
                if citation_id is None:
                    continue

                # Prefer explicitly public documents when distribution metadata is present
                distribution = str(item.get("distribution", "PUBLIC")).upper()
                if distribution and distribution != "PUBLIC":
                    continue

                pdf_rel_path: str | None = None
                for dl in item.get("downloads", []) or []:
                    links = dl.get("links") or {}
                    candidate = links.get("pdf") or links.get("fulltext")
                    if candidate and str(candidate).lower().endswith(".pdf"):
                        pdf_rel_path = str(candidate)
                        break

                if not pdf_rel_path:
                    continue

                doc_id = f"nasa_{citation_id}"
                out_file = target_dir / f"{doc_id}.pdf"
                if doc_id in seen_ids and out_file.exists():
                    stats.skipped += 1
                    fetched_for_query += 1
                    continue

                pdf_url = (
                    pdf_rel_path
                    if pdf_rel_path.startswith("http")
                    else f"{NASA_NTRS_BASE_URL}{pdf_rel_path}"
                )
                title = _normalize_whitespace(str(item.get("title") or doc_id))

                try:
                    pdf_bytes = fetch_bytes(pdf_url, user_agent=user_agent, timeout=60)
                    if not _is_valid_pdf(pdf_bytes):
                        LOGGER.warning("Skipping %s: response is not a valid PDF", pdf_url)
                        stats.failed += 1
                        continue
                    out_file.write_bytes(pdf_bytes)
                    record = DocumentRecord(
                        doc_id=doc_id,
                        source="nasa_ntrs",
                        category=category,
                        title=title,
                        url=pdf_url,
                        license="US-Public-Domain",
                        file_path=str(out_file),
                        file_type="pdf",
                        sha256=compute_sha256(out_file),
                        file_size_bytes=len(pdf_bytes),
                        fetched_at=utc_now_iso(),
                        domain_tags=["aerospace", "systems_engineering", query.lower().replace(" ", "_")],
                    )
                    append_manifest(manifest_path, record)
                    seen_ids.add(doc_id)
                    stats.downloaded += 1
                    fetched_for_query += 1
                    LOGGER.info("Downloaded NASA NTRS %s (%s)", doc_id, title[:70])
                    time.sleep(delay_sec)
                except Exception as exc:
                    LOGGER.warning("Failed downloading %s: %s", pdf_url, exc)
                    stats.failed += 1

            page_from += len(results)
            if len(results) < page_size:
                break

    return stats


def download_ietf_rfcs(
    *,
    rfc_numbers: list[int],
    output_dir: Path,
    manifest_path: Path,
    seen_ids: set[str],
    category: str = "icds_and_specs",
    formats: list[str] | None = None,
    delay_sec: float = 0.5,
    user_agent: str = "TechTranslate-CS4824/0.1",
    dry_run: bool = False,
) -> DownloadStats:
    """Download selected IETF RFCs in PDF and/or plain text format."""
    stats = DownloadStats()
    selected_formats = formats or ["pdf", "txt"]
    target_dir = output_dir / category / "ietf_rfcs"

    if not dry_run:
        target_dir.mkdir(parents=True, exist_ok=True)

    for rfc_num in rfc_numbers:
        for fmt in selected_formats:
            ext = fmt.lower().lstrip(".")
            doc_id = f"ietf_rfc{rfc_num}_{ext}"
            out_file = target_dir / f"rfc{rfc_num}.{ext}"
            url = f"{IETF_RFC_BASE_URL}/rfc{rfc_num}.{ext}"

            if dry_run:
                LOGGER.info("[DRY RUN] IETF RFC: would download %s -> %s", url, out_file)
                stats.planned += 1
                continue

            if doc_id in seen_ids and out_file.exists():
                stats.skipped += 1
                continue

            try:
                content = fetch_bytes(url, user_agent=user_agent, timeout=45)
                if ext == "pdf" and not _is_valid_pdf(content):
                    LOGGER.warning("Skipping %s: invalid PDF payload", url)
                    stats.failed += 1
                    continue

                out_file.write_bytes(content)
                record = DocumentRecord(
                    doc_id=doc_id,
                    source="ietf_rfcs",
                    category=category,
                    title=f"IETF RFC {rfc_num} ({ext.upper()})",
                    url=url,
                    license="IETF-Trust",
                    file_path=str(out_file),
                    file_type=ext,
                    sha256=compute_sha256(out_file),
                    file_size_bytes=len(content),
                    fetched_at=utc_now_iso(),
                    domain_tags=["networking", "protocol_spec", "rfc"],
                )
                append_manifest(manifest_path, record)
                seen_ids.add(doc_id)
                stats.downloaded += 1
                LOGGER.info("Downloaded %s", out_file.name)
                time.sleep(delay_sec)
            except Exception as exc:
                LOGGER.warning("Failed downloading %s: %s", url, exc)
                stats.failed += 1

    return stats


def _parse_arxiv_atom(xml_bytes: bytes) -> list[dict[str, str]]:
    """Parse arXiv Atom feed entries into structured dicts."""
    root = ET.fromstring(xml_bytes)
    entries: list[dict[str, str]] = []

    for entry in root.findall("atom:entry", ATOM_NS):
        entry_id = (entry.findtext("atom:id", default="", namespaces=ATOM_NS) or "").strip()
        title = _normalize_whitespace(
            entry.findtext("atom:title", default="", namespaces=ATOM_NS) or ""
        )
        if not entry_id:
            continue

        short_id = entry_id.rstrip("/").split("/abs/")[-1].replace("/", "_")
        pdf_url = ""
        for link in entry.findall("atom:link", ATOM_NS):
            if link.attrib.get("title") == "pdf" or link.attrib.get("type") == "application/pdf":
                pdf_url = link.attrib.get("href", "")
                break
        if not pdf_url:
            pdf_url = f"https://arxiv.org/pdf/{short_id}.pdf"
        elif pdf_url.startswith("http://"):
            pdf_url = "https://" + pdf_url[len("http://") :]

        entries.append(
            {
                "short_id": short_id,
                "title": title or short_id,
                "pdf_url": pdf_url,
            }
        )
    return entries


def download_arxiv(
    *,
    categories: list[str],
    output_dir: Path,
    manifest_path: Path,
    seen_ids: set[str],
    category: str = "research_papers",
    max_results_per_category: int = 20,
    delay_sec: float = 3.1,
    user_agent: str = "TechTranslate-CS4824/0.1",
    dry_run: bool = False,
) -> DownloadStats:
    """Download CS & engineering papers from arXiv respecting its >=3s rate limit."""
    stats = DownloadStats()
    target_dir = output_dir / category / "arxiv"
    effective_delay = max(delay_sec, 3.0)

    for arxiv_cat in categories:
        if dry_run:
            LOGGER.info(
                "[DRY RUN] arXiv: would query cat:%s (up to %d PDFs) -> %s",
                arxiv_cat,
                max_results_per_category,
                target_dir,
            )
            stats.planned += max_results_per_category
            continue

        target_dir.mkdir(parents=True, exist_ok=True)
        params = urllib.parse.urlencode(
            {
                "search_query": f"cat:{arxiv_cat}",
                "start": 0,
                "max_results": max_results_per_category,
                "sortBy": "submittedDate",
                "sortOrder": "descending",
            }
        )
        query_url = f"{ARXIV_API_URL}?{params}"

        try:
            xml_bytes = fetch_bytes(query_url, user_agent=user_agent, timeout=45)
            entries = _parse_arxiv_atom(xml_bytes)
        except Exception as exc:
            LOGGER.error("arXiv API query failed for %s: %s", arxiv_cat, exc)
            stats.failed += 1
            continue

        time.sleep(effective_delay)

        for entry in entries:
            short_id = entry["short_id"]
            doc_id = f"arxiv_{short_id}"
            out_file = target_dir / f"{short_id}.pdf"

            if doc_id in seen_ids and out_file.exists():
                stats.skipped += 1
                continue

            try:
                pdf_bytes = fetch_bytes(entry["pdf_url"], user_agent=user_agent, timeout=60)
                if not _is_valid_pdf(pdf_bytes):
                    LOGGER.warning("Skipping %s: invalid PDF payload", entry["pdf_url"])
                    stats.failed += 1
                    continue

                out_file.write_bytes(pdf_bytes)
                record = DocumentRecord(
                    doc_id=doc_id,
                    source="arxiv",
                    category=category,
                    title=entry["title"],
                    url=entry["pdf_url"],
                    license="arXiv-Non-Exclusive",
                    file_path=str(out_file),
                    file_type="pdf",
                    sha256=compute_sha256(out_file),
                    file_size_bytes=len(pdf_bytes),
                    fetched_at=utc_now_iso(),
                    domain_tags=["research_paper", arxiv_cat],
                )
                append_manifest(manifest_path, record)
                seen_ids.add(doc_id)
                stats.downloaded += 1
                LOGGER.info("Downloaded arXiv %s (%s)", short_id, entry["title"][:70])
                time.sleep(effective_delay)
            except Exception as exc:
                LOGGER.warning("Failed downloading arXiv %s: %s", short_id, exc)
                stats.failed += 1

    return stats


def download_software_docs(
    *,
    repos: list[dict[str, Any]],
    output_dir: Path,
    manifest_path: Path,
    seen_ids: set[str],
    category: str = "software_docs",
    max_files_per_repo: int = 25,
    min_file_bytes: int = 1000,
    include_extensions: list[str] | None = None,
    dry_run: bool = False,
) -> DownloadStats:
    """Sparse-checkout public documentation repositories and index technical docs."""
    stats = DownloadStats()
    allowed_exts = {ext.lower() for ext in (include_extensions or [".md", ".rst"])}
    base_dir = output_dir / category

    for repo in repos:
        name = repo["name"]
        url = repo["url"]
        sparse_path = repo["sparse_path"]
        license_name = str(repo.get("license", "Open-Source"))
        domain_tags = list(repo.get("domain_tags", ["software_docs", name]))
        repo_dir = base_dir / name

        if dry_run:
            LOGGER.info(
                "[DRY RUN] software_docs: would sparse-clone %s (%s, up to %d files) -> %s",
                url,
                sparse_path,
                max_files_per_repo,
                repo_dir,
            )
            stats.planned += max_files_per_repo
            continue

        base_dir.mkdir(parents=True, exist_ok=True)
        try:
            if not (repo_dir / ".git").exists():
                subprocess.run(
                    [
                        "git",
                        "clone",
                        "--depth",
                        "1",
                        "--filter=blob:none",
                        "--sparse",
                        url,
                        str(repo_dir),
                    ],
                    check=True,
                    capture_output=True,
                    text=True,
                )
            subprocess.run(
                ["git", "-C", str(repo_dir), "sparse-checkout", "set", sparse_path],
                check=True,
                capture_output=True,
                text=True,
            )
        except (subprocess.CalledProcessError, FileNotFoundError) as exc:
            LOGGER.error("Git sparse checkout failed for %s: %s", name, exc)
            stats.failed += 1
            continue

        docs_root = repo_dir / sparse_path
        if not docs_root.exists():
            LOGGER.warning("Sparse path %s not found in %s", docs_root, name)
            stats.failed += 1
            continue

        candidates = sorted(
            p
            for p in docs_root.rglob("*")
            if p.is_file()
            and p.suffix.lower() in allowed_exts
            and not p.name.startswith("_")
            and p.stat().st_size >= min_file_bytes
        )

        indexed = 0
        for doc_path in candidates:
            if indexed >= max_files_per_repo:
                break

            rel_id = doc_path.relative_to(repo_dir).as_posix().replace("/", "__")
            doc_id = f"softdoc_{name}__{rel_id}"
            if doc_id in seen_ids:
                stats.skipped += 1
                indexed += 1
                continue

            record = DocumentRecord(
                doc_id=doc_id,
                source=f"software_docs:{name}",
                category=category,
                title=doc_path.stem.replace("-", " ").replace("_", " "),
                url=url,
                license=license_name,
                file_path=str(doc_path),
                file_type=doc_path.suffix.lower().lstrip("."),
                sha256=compute_sha256(doc_path),
                file_size_bytes=doc_path.stat().st_size,
                fetched_at=utc_now_iso(),
                domain_tags=domain_tags,
            )
            append_manifest(manifest_path, record)
            seen_ids.add(doc_id)
            stats.downloaded += 1
            indexed += 1

        LOGGER.info("Indexed %d software docs from %s", indexed, name)

    return stats


def run_download_pipeline(
    config: dict[str, Any],
    *,
    selected_sources: list[str] | None = None,
    limit: int | None = None,
    dry_run: bool = False,
) -> dict[str, DownloadStats]:
    """Run enabled raw-document fetchers according to data_sources.yaml."""
    output_dir = Path(config.get("output_dir", "data/raw"))
    manifest_path = Path(config.get("manifest_path", output_dir / "manifest.jsonl"))
    rate_limits = config.get("rate_limits", {})
    user_agent = str(rate_limits.get("default_user_agent", "TechTranslate-CS4824/0.1"))
    sources_cfg = config.get("sources", {})

    all_source_names = ["nasa_ntrs", "ietf_rfcs", "arxiv", "software_docs"]
    if not selected_sources or "all" in selected_sources:
        targets = all_source_names
    else:
        targets = selected_sources

    seen_ids = load_manifest_ids(manifest_path)
    summary: dict[str, DownloadStats] = {}

    if "nasa_ntrs" in targets:
        cfg = sources_cfg.get("nasa_ntrs", {})
        if cfg.get("enabled", True):
            max_per_query = limit if limit is not None else int(cfg.get("max_results_per_query", 25))
            summary["nasa_ntrs"] = download_nasa_ntrs(
                queries=list(cfg.get("queries", [])),
                output_dir=output_dir,
                manifest_path=manifest_path,
                seen_ids=seen_ids,
                category=str(cfg.get("category", "icds_and_specs")),
                max_results_per_query=max_per_query,
                delay_sec=float(rate_limits.get("nasa_ntrs_delay_sec", 1.0)),
                user_agent=user_agent,
                dry_run=dry_run,
            )

    if "ietf_rfcs" in targets:
        cfg = sources_cfg.get("ietf_rfcs", {})
        if cfg.get("enabled", True):
            rfc_nums = [int(n) for n in cfg.get("rfc_numbers", [])]
            if limit is not None:
                rfc_nums = rfc_nums[:limit]
            summary["ietf_rfcs"] = download_ietf_rfcs(
                rfc_numbers=rfc_nums,
                output_dir=output_dir,
                manifest_path=manifest_path,
                seen_ids=seen_ids,
                category=str(cfg.get("category", "icds_and_specs")),
                formats=list(cfg.get("formats", ["pdf", "txt"])),
                delay_sec=float(rate_limits.get("ietf_delay_sec", 0.5)),
                user_agent=user_agent,
                dry_run=dry_run,
            )

    if "arxiv" in targets:
        cfg = sources_cfg.get("arxiv", {})
        if cfg.get("enabled", True):
            max_per_cat = limit if limit is not None else int(cfg.get("max_results_per_category", 20))
            summary["arxiv"] = download_arxiv(
                categories=list(cfg.get("categories", [])),
                output_dir=output_dir,
                manifest_path=manifest_path,
                seen_ids=seen_ids,
                category=str(cfg.get("category", "research_papers")),
                max_results_per_category=max_per_cat,
                delay_sec=float(rate_limits.get("arxiv_delay_sec", 3.1)),
                user_agent=user_agent,
                dry_run=dry_run,
            )

    if "software_docs" in targets:
        cfg = sources_cfg.get("software_docs", {})
        if cfg.get("enabled", True):
            max_files = limit if limit is not None else int(cfg.get("max_files_per_repo", 25))
            summary["software_docs"] = download_software_docs(
                repos=list(cfg.get("repos", [])),
                output_dir=output_dir,
                manifest_path=manifest_path,
                seen_ids=seen_ids,
                category=str(cfg.get("category", "software_docs")),
                max_files_per_repo=max_files,
                min_file_bytes=int(cfg.get("min_file_bytes", 1000)),
                include_extensions=list(cfg.get("include_extensions", [".md", ".rst"])),
                dry_run=dry_run,
            )

    return summary
