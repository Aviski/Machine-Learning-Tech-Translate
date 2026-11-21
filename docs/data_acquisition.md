# Raw Technical Document Acquisition Guide

This guide documents how to legally, reproducibly, and programmatically download **raw, complex technical documents** for the TechTranslate pipeline (`data/raw/`), aligned with our CS 4824 project proposal.

---

## 1. What We Need (Target Corpus Design)

Our proposal focuses on bridging the gap between dense engineering artifacts and non-technical stakeholders (product managers, executives, clients, and newly onboarded engineers). To train a complexity estimator that generalizes—and to test LLM outline rewriting across realistic formats—we should collect documents across **three primary domains** plus an **optional calibration set**:

| Folder under `data/raw/` | Document Types | Why It Matters | Target Initial Count |
| --- | --- | --- | --- |
| `icds_and_specs/` | Interface Control Documents (ICDs), system specs, IETF RFCs, NIST/CCSDS standards | High acronym density, strict interface requirements, tables, protocols — core use case in the proposal | 75–150 docs |
| `research_papers/` | CS & engineering research papers (arXiv PDFs / LaTeX) | Dense equations, formal definitions, structured sections, high syntactic complexity | 100–200 docs |
| `software_docs/` | OpenAPI/Swagger specs, architecture docs, PEPs, Kubernetes/Linux kernel docs | Real-world API documentation, code snippets, developer jargon, moderate-to-high complexity | 100–200 docs |
| *(Optional)* `benchmarks/` | Existing simplification & technical summary corpora (e.g., PLOS, eLife, ASSET, arXiv-summarization) | Useful for calibrating complexity scores and validating evaluation metrics (SARI / ACCESS) | Reference only |

> **Why include moderate-complexity docs too?**  
> If every document in our dataset is maximally dense, the ML complexity estimator won't learn a meaningful gradient of technicality. Mixing very dense ICDs/RFCs/papers with clearer developer guides and executive overviews gives the regression/ordinal model a full complexity spectrum to learn from.

---

## 2. Best Public Sources & How to Download Them

All sources below are **public domain or open-access** and provide official APIs or bulk downloads without scraping paywalled sites.

### A. Interface Control Documents (ICDs) & Aerospace/Systems Specs — **NASA NTRS API**
NASA's Technical Reports Server (already referenced in our proposal!) hosts thousands of public-domain Interface Control Documents, Software Design Documents, and Systems Engineering reports as raw PDFs.

- **Endpoint:** `https://ntrs.nasa.gov/api/citations/search`
- **License:** U.S. Government public domain (verify `distribution: "PUBLIC"` in metadata)
- **How to query & download PDFs:**

```python
import time
import requests
from pathlib import Path

SEARCH_URL = "https://ntrs.nasa.gov/api/citations/search"
OUT_DIR = Path("data/raw/icds_and_specs/nasa_ntrs")
OUT_DIR.mkdir(parents=True, exist_ok=True)

params = {
    "q": "Interface Control Document",
    "page.size": 25,
    "page.from": 0,
}
headers = {"User-Agent": "TechTranslate-CS4824/0.1 (Virginia Tech ML Research)"}

resp = requests.get(SEARCH_URL, params=params, headers=headers, timeout=30)
resp.raise_for_status()

for item in resp.json().get("results", []):
    citation_id = item["id"]
    for dl in item.get("downloads", []):
        pdf_path = dl.get("links", {}).get("pdf")
        if not pdf_path:
            continue
        pdf_url = f"https://ntrs.nasa.gov{pdf_path}"
        out_file = OUT_DIR / f"nasa_{citation_id}.pdf"
        if not out_file.exists():
            pdf_resp = requests.get(pdf_url, headers=headers, timeout=60)
            pdf_resp.raise_for_status()
            out_file.write_bytes(pdf_resp.content)
            time.sleep(1.0)  # polite rate limit
        break
```

**Good search queries for NTRS:**
- `"Interface Control Document"`
- `"System Requirements Specification"`
- `"Software Architecture Document"`
- `"Flight Software"` or `"Telemetry Interface"`

---

### B. Protocol & Network Specifications — **IETF RFCs**
IETF RFCs are goldmines of complex technical writing: heavy acronyms, formal state machines, wire-format diagrams, and strict normative language (`MUST`, `SHOULD NOT`). Even better, RFCs are available in **both PDF and clean plain text/XML**, making them ideal for testing our PDF extractor against clean ground-truth text.

- **Direct URLs:**
  - Text: `https://www.rfc-editor.org/rfc/rfc{NUMBER}.txt`
  - PDF: `https://www.rfc-editor.org/rfc/rfc{NUMBER}.pdf`
  - Full index: `https://www.rfc-editor.org/rfc/rfc-index.xml`
- **Quick CLI download of selected complex RFCs:**

```bash
mkdir -p data/raw/icds_and_specs/ietf_rfcs
for num in 7540 8446 9000 6749 4271 9110 8259; do
  curl -sSL "https://www.rfc-editor.org/rfc/rfc${num}.pdf" \
    -o "data/raw/icds_and_specs/ietf_rfcs/rfc${num}.pdf"
  curl -sSL "https://www.rfc-editor.org/rfc/rfc${num}.txt" \
    -o "data/raw/icds_and_specs/ietf_rfcs/rfc${num}.txt"
  sleep 0.5
done
```

- **Bulk mirror (if scaling up):** `rsync -avz --delete rsync.rfc-editor.org::rfcs-text-only data/raw/icds_and_specs/ietf_rfcs/` (filter to a subset first — the full archive is >9,500 RFCs).

---

### C. Cybersecurity, Aerospace & Engineering Standards — **NIST & CCSDS**
- **NIST Special Publications (SP 800-series):** Cryptographic standards, zero-trust architecture, risk management frameworks (public domain PDFs via `https://csrc.nist.gov/publications/sp`, e.g., SP 800-53, SP 800-63B, SP 800-207).
- **CCSDS Blue Books (Space Data Systems):** Real aerospace telemetry/command protocol specifications (`https://public.ccsds.org/Publications/BlueBooks.aspx`).

---

### D. CS & Engineering Research Papers — **arXiv API**
arXiv provides free programmatic access to PDFs (and LaTeX source tarballs) across computer science and engineering.

- **Recommended categories:**
  - `cs.SE` (Software Engineering)
  - `cs.DC` (Distributed, Parallel, and Cluster Computing)
  - `cs.OS` (Operating Systems)
  - `cs.AR` (Hardware Architecture)
  - `cs.CR` (Cryptography & Security)
  - `eess.SP` (Signal Processing)
- **Rate limit rule:** arXiv explicitly requests **at most 1 request every 3 seconds** and a single connection at a time.
- **Python example using `arxiv`:**

```python
import arxiv
from pathlib import Path

OUT_DIR = Path("data/raw/research_papers/arxiv")
OUT_DIR.mkdir(parents=True, exist_ok=True)

client = arxiv.Client(page_size=25, delay_seconds=3.1, num_retries=3)
search = arxiv.Search(
    query="cat:cs.SE OR cat:cs.DC OR cat:cs.OS",
    max_results=50,
    sort_by=arxiv.SortCriterion.SubmittedDate,
)

for result in client.results(search):
    paper_id = result.get_short_id().replace("/", "_")
    result.download_pdf(dirpath=str(OUT_DIR), filename=f"{paper_id}.pdf")
```

- **Scaling up (1,000+ papers):** Instead of hammering the API, download the [Kaggle arXiv metadata snapshot](https://www.kaggle.com/datasets/Cornell-University/arxiv) or use arXiv's bulk S3 access (or HuggingFace `ccdv/arxiv-summarization` for pre-extracted text).

---

### E. Software Architecture & API Documentation — **Git Sparse Checkout & OpenAPI Specs**
Software docs live cleanly in public Git repositories as Markdown, reStructuredText, or OpenAPI YAML/JSON — no messy web scraping needed.

1. **Git Sparse Checkout (fast, downloads only the docs folder):**

```bash
# Python Enhancement Proposals (PEPs) — technical design specifications
git clone --depth 1 --filter=blob:none --sparse https://github.com/python/peps.git data/raw/software_docs/python_peps
git -C data/raw/software_docs/python_peps sparse-checkout set peps

# Kubernetes Architecture & Concepts docs
git clone --depth 1 --filter=blob:none --sparse https://github.com/kubernetes/website.git data/raw/software_docs/kubernetes_docs
git -C data/raw/software_docs/kubernetes_docs sparse-checkout set content/en/docs/concepts content/en/docs/reference

# Linux Kernel technical documentation
git clone --depth 1 --filter=blob:none --sparse https://github.com/torvalds/linux.git data/raw/software_docs/linux_docs
git -C data/raw/software_docs/linux_docs sparse-checkout set Documentation/networking Documentation/mm
```

2. **Real-World OpenAPI / Swagger API Specifications (`APIs.guru`):**
   - Index JSON: `https://api.apis.guru/v2/list.json`
   - Contains thousands of real REST API specs (AWS, Stripe, GitHub, Kubernetes, etc.) with endpoints, schemas, auth flows, and error codes. Great for testing our API documentation use case.

---

### F. Auxiliary Calibration & Benchmark Datasets (HuggingFace)
To calibrate our complexity features and benchmark against published text simplification work (including the SARI & ACCESS papers in our proposal's references):

```python
from datasets import load_dataset

# Scientific papers paired with plain-language summaries (great for complexity contrast)
plos = load_dataset("pszemraj/scientific_lay_summarisation-plos-norm")
elife = load_dataset("pszemraj/scientific_lay_summarisation-elife-norm")

# Sentence-level simplification benchmark (for SARI evaluation checks)
asset = load_dataset("facebook/asset", "validation")
```

---

## 3. Metadata Tracking (`data/raw/manifest.jsonl`)

Every downloaded file should append one JSON line to `data/raw/manifest.jsonl` so the entire team can trace provenance, licenses, and avoid duplicates:

```json
{
  "doc_id": "nasa_20150010976",
  "source": "nasa_ntrs",
  "category": "icds_and_specs",
  "title": "Example NASA Interface Control Document",
  "url": "https://ntrs.nasa.gov/api/citations/20150010976/downloads/20150010976.pdf",
  "license": "US-Public-Domain",
  "file_path": "data/raw/icds_and_specs/nasa_ntrs/nasa_20150010976.pdf",
  "file_type": "pdf",
  "sha256": "<hex-digest>",
  "fetched_at": "2026-09-20T14:30:00Z",
  "domain_tags": ["aerospace", "icd", "systems_engineering"]
}
```

---

## 4. Quality Filtering Checklist (Before Feature Extraction)

Raw technical PDFs are notoriously noisy. Immediately after downloading and extracting text (`src/techtranslate/ingestion/pdf_extractor.py`), filter documents using `src/techtranslate/ingestion/quality_filter.py`:

1. **Extractable Text vs. Scanned PDFs:** Reject or flag PDFs where PyMuPDF extracts `< 100` characters per page (likely scanned images requiring OCR like Tesseract/Marker).
2. **Length Bounds:** Keep documents between `300` and `40,000` words (or chunk long ICDs/specs by section heading so inputs fit model context windows cleanly).
3. **Alpha-Character Ratio:** Filter out pages dominated by raw hex dumps, corrupted font encodings, or massive numerical tables (`alpha_ratio < 0.65`).
4. **Language Filter:** Verify English (`en`) to keep readability metrics (Flesch-Kincaid, Gunning Fog, SMOG) valid.
5. **Deduplication:** Drop exact duplicates via `sha256` and near-duplicates across versions/revisions.
6. **Boilerplate Stripping:** Remove repeated headers/footers, page numbers, table-of-contents dot leaders, and reference bibliographies before computing complexity features so citation lists don't artificially inflate jargon/readability scores.

---

## 5. Team Storage & VT ARC Workflow

- **Do NOT commit raw PDFs to Git.** `data/raw/**` is gitignored to keep the repository lightweight.
- **Sharing the corpus across the 4-person team:**
  - Store the canonical shared snapshot in our VT ARC group directory (e.g., `/projects/<group_name>/techtranslate/data/raw/`) or a shared Google Drive folder, and version only `manifest.jsonl` or split IDs if needed.
- **Important VT ARC Note:** Compute nodes allocated via Slurm generally **do not have outbound internet access**. Run `scripts/download_docs.py` locally or on a VT ARC login/data-transfer node, then transfer via `rsync` / Globus before submitting Slurm jobs (`scripts/slurm/train_complexity_model.sbatch`).

```bash
# Example transfer from local machine to VT ARC
rsync -avz --progress data/raw/ <pid>@tinkercliffs1.arc.vt.edu:/projects/<group>/techtranslate/data/raw/
```

---

## 6. Licensing & Politeness Rules

- Only download documents with clear public-domain or open-access licenses (NASA/NIST public domain, IETF, arXiv, MIT/Apache/CC-BY repos).
- Always set a descriptive `User-Agent` header identifying the academic project.
- Respect published rate limits (e.g., `>= 3.0s` delay for arXiv, `>= 1.0s` for NASA NTRS).
- Cache downloaded files locally and check `if not out_file.exists()` before re-requesting so reruns are idempotent.
