# TechTranslate

**CS 4824: Machine Learning (Fall 2026) — Virginia Tech**

TechTranslate is an end-to-end machine learning web application that analyzes the technical complexity of dense engineering documents (ICDs, RFCs, system specs, API docs, and research papers) and translates them into clear, audience-tailored explanations while preserving critical technical facts.

> See [Machine Learning Project Proposal.pdf](Machine%20Learning%20Project%20Proposal.pdf) for the original project proposal.

## Team
- Ryan Lee
- Erik Doust
- Avi Patel
- Michael Herrera

---

## Key Features

- **Flexible Input (PDF or Paragraphs)**: Upload native-text technical PDFs (up to 20 MB) or paste technical paragraphs directly in the browser.
- **Layout-Aware PDF Extraction**: Uses PyMuPDF block geometry, vertical spacing, and first-line indentation (`extract_pdf_paragraphs`) to detect true paragraph boundaries and strip repeated headers/footers.
- **Separate vs. Single-Block Ingestion**: Process paragraphs individually (with per-paragraph complexity badges and side-by-side comparison) or treat the entire document as one unified block.
- **Trained Ordinal ML Complexity Classifier**: Extracts 10 linguistic/domain features (Flesch-Kincaid grade, Gunning Fog, sentence length, acronym density, math-symbol density, Zipf vocabulary rarity, word length) and classifies each passage as **`LOW`**, **`MED`**, or **`HIGH`** complexity using our trained cumulative-link Ordinal Logistic Regression model (`90.1%` test accuracy, `0.902` macro-F1).
- **Batched, Context-Preserving Dynamic Translation**: Scores every paragraph locally, annotates each with its ML complexity tier, simplification level (`light` / `moderate` / `heavy`), and detected jargon, and sends ~1,500-word batches with rolling context to the **VT ARC OpenAI-compatible LLM API (`gpt-oss-120b`)** to minimize API calls while maintaining document flow.
- **Audience & Format Controls**: Defaults to **General Audience** (Grade 8), with presets for **Executive / Investor**, **Product Manager**, and **Newly Onboarded Engineer**, plus **Plain Paragraphs** or **Structured Outline** output modes and a **Dry-Run** mode to preview scores and prompts without calling the LLM.
- **Downloadable Export**: Download translated output as a formatted **PDF** (generated in-memory via PyMuPDF Story), plain **`.txt`**, or copy directly to clipboard.

---

## Architecture

```text
React + TypeScript + Tailwind UI (frontend/)
   │  HTTP (JSON text / multipart PDF upload / PDF export)
   ▼
FastAPI Backend (src/techtranslate/api/main.py)
   │  ingest_text() / ingest_pdf_bytes() → translate_units()
   ▼
Core Pipeline (src/techtranslate/pipeline.py)
   ├─ 1. Ingestion & PDF Layout Extraction (src/techtranslate/ingestion/)
   ├─ 2. Feature Extraction & Ordinal ML Scoring (src/techtranslate/features/, models/)
   ├─ 3. Batching, Jargon Extraction & Dynamic Prompts (src/techtranslate/rewriter/, prompts/)
   ├─ 4. VT ARC LLM Client (src/techtranslate/rewriter/llm_client.py → gpt-oss-120b)
   └─ 5. In-Memory PDF Export (src/techtranslate/export/pdf_exporter.py)
```

---

## Project Structure

```text
machine-learning-tech-translate/
├── Makefile                    # One-command dev runner (`make start`)
├── pyproject.toml              # Package metadata & dependencies
├── requirements.txt            # Python dependencies
├── checkpoints/
│   └── complexity_model/       # Trained ordinal & OvR model bundles, metrics, plots
├── configs/
│   ├── data_sources.yaml       # Raw corpus acquisition config
│   └── llm_rewrite.yaml        # VT ARC LLM endpoint, model, prompts, and audience presets
├── docs/
│   ├── TechTranslate_Build_Plan.md
│   └── data_acquisition.md     # Raw corpus download instructions
├── frontend/                   # React + TypeScript + Tailwind CSS v4 (Vite) web app
│   ├── src/
│   │   ├── components/         # InputPanel, ResultsPanel, ComplexityBadge
│   │   ├── api.ts              # Typed FastAPI client
│   │   └── types.ts            # TypeScript request/response types
│   └── package.json
├── prompts/
│   ├── baseline_simplify.txt
│   ├── guided_translate.txt        # Single-passage ML-guided prompt
│   ├── guided_batch_translate.txt  # Batched annotated prompt with rolling context
│   └── guided_outline.txt          # Structured outline prompt
├── scripts/                    # Data acquisition, feature building, plotting, Slurm scripts
├── src/techtranslate/
│   ├── api/                    # FastAPI app (`main.py`) & Pydantic schemas (`schemas.py`)
│   ├── export/                 # PyMuPDF Story PDF exporter
│   ├── features/               # 10-feature linguistic & technical complexity extractor
│   ├── ingestion/              # Downloaders, PyMuPDF extractor, chunker, quality filter
│   ├── models/                 # Ordinal & OvR logistic regression training + inference
│   ├── rewriter/               # Jargon extractor, prompt builders, VT ARC LLM client
│   └── pipeline.py             # End-to-end ingestion → ML scoring → batched translation
└── tests/                      # Unit tests for ingestion, features, and ML models
```

---

## Setup & Configuration

### 1. Backend (Python 3.10+)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

### 2. Frontend (Node.js 18+)

```bash
npm --prefix frontend install
```

### 3. Configure the VT ARC LLM API

Create a `.env` file in the repository root with your VT ARC API key (this file is gitignored):

```env
API_KEY=your_vt_arc_api_key_here
```

Default LLM settings live in [configs/llm_rewrite.yaml](configs/llm_rewrite.yaml):
- `base_url`: `https://llm-api.arc.vt.edu/api/v1/`
- `model_name`: `gpt-oss-120b`
- `temperature`: `0.2`, `max_tokens`: `3000`, `timeout_ms`: `60000`

You can override the model name in `configs/llm_rewrite.yaml`, via the `LLM_MODEL_NAME` environment variable, or directly in the UI's **LLM settings** drawer. Without an `API_KEY`, the app automatically enables **Dry-Run Preview** mode so you can still test ingestion, ML complexity scoring, and dynamic prompt generation.

---

## Running the Application

### Development Mode (Backend + Frontend together)

```bash
make start
```

This starts both servers concurrently and stops both cleanly on `Ctrl+C`:
- **Frontend (Vite + HMR)**: `http://localhost:5173` (proxies `/api` requests to port `8000`)
- **Backend (FastAPI)**: `http://127.0.0.1:8000` (interactive API docs at `http://127.0.0.1:8000/docs`)

### Other Make Targets

```bash
make backend   # Run FastAPI only on port 8000
make frontend  # Run Vite dev server only on port 5173
make build     # Type-check & build frontend/dist (auto-served by FastAPI at http://127.0.0.1:8000)
```

---

## ML Data & Testing Commands

```bash
# Run Python unit tests
.venv/bin/python -m unittest discover -s tests -v

# Preview starter corpus downloads (see docs/data_acquisition.md for full corpus setup)
.venv/bin/python scripts/download_docs.py --dry-run --limit 5
```
