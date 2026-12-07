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

## How We Built TechTranslate

1. **Corpus Acquisition (`scripts/download_docs.py`, `src/techtranslate/ingestion/downloader.py`)**
   - Built programmatic, rate-limited downloaders to pull real-world complex technical documents across four domains: NASA NTRS Interface Control Documents (ICDs) & system specs, IETF RFCs, arXiv CS/engineering research papers, and open-source software/API documentation (Python PEPs, Kubernetes docs, etc.). 
   - Utilized AI Agents to scrape open-access technical documentations for more raw data points.
2. **Extraction, Chunking & Manual Curation (`scripts/extract_and_chunk.py`, `src/techtranslate/ingestion/`)**
   - Extracted native text from PDFs, RFC `.txt`, Markdown, and `.rst` files while filtering out scanned pages, low-alpha numeric tables, repeated headers/footers, and reference/TOC noise.
   - Chunked documents into coherent paragraphs and personally reviewed and edited passages so each chunk stood on its own with complete technical context.![Image of Excel sheet of cleaning and processing data](./checkpoints/application_examples/excel_data.png)
3. **10-Feature Engineering (`src/techtranslate/features/complexity_features.py`, `scripts/build_feature_arrays.py`)**
   - Extracted 10 interpretable linguistic and technical-density features per paragraph: `avg_words_per_sentence`, `flesch_kincaid_grade`, `gunning_fog`, `acronym_count`, `acronym_density`, `math_symbol_count`, `math_symbol_density`, `rare_word_ratio`, `mean_zipf_frequency`, and `mean_word_length`.
4. **Human + AI-Assisted Labeling**
   - Curated a balanced dataset of **501** technical paragraphs (`400` train / `101` held-out test), personally reviewing and labeling each passage (with AI-assisted rubric consistency checks) into three ordered complexity tiers: **`LOW`**, **`MED`**, and **`HIGH`**.
5. **Model Selection: One-vs-Rest → Ordinal Logistic Regression (`src/techtranslate/models/`, `scripts/compare_models.py`)**
   - Started with a **One-vs-Rest (OvR) Logistic Regression** baseline (`84.0%` 5-fold CV accuracy, `0.833` macro-F1). Because OvR treats `LOW`, `MED`, and `HIGH` as unordered classes, it can assign inconsistent probabilities across adjacent tiers.
![Confusion Matrix for One-vs-Rest regression model](./checkpoints/complexity_model/plots/confusion_matrix_and_metrics.png)
   - Switched to a **Cumulative-Link Ordinal Logistic Regression** model (`src/techtranslate/models/ordinal.py`) that learns a single shared complexity weight vector plus ordered thresholds — naturally respecting `LOW < MED < HIGH` and yielding a continuous `[0, 1]` expected complexity score. 
![Confusion Matrix for Ordinal regression model](./checkpoints/complexity_model/plots/ordinal_confusion_matrix_and_metrics.png)
   - **Results (5-fold CV & held-out 101-sample test set)**:
     - 5-fold CV improved from **84.0% → 87.5%** accuracy (`0.833 → 0.875` macro-F1).
     - Held-out test accuracy reached **90.1%** (`91/101`) with **0.902 macro-F1** and **zero extreme errors** (0 `LOW ↔ HIGH` confusions):
       - `LOW`: `0.970` F1, `0.987` ROC-AUC
       - `MED`: `0.857` F1, `0.958` ROC-AUC
       - `HIGH`: `0.879` F1, `0.986` ROC-AUC
   ![Ordinal training loss and curves](./checkpoints/complexity_model/plots/ordinal_training_curves.png)
6. **VT ARC LLM API Integration (`src/techtranslate/rewriter/llm_client.py`, `configs/llm_rewrite.yaml`)**
   - Configured an async OpenAI-compatible client targeting Virginia Tech's ARC LLM endpoint (`https://llm-api.arc.vt.edu/api/v1/`) with `gpt-oss-120b` and `.env`-backed `API_KEY` authentication.
7. **Full End-to-End Application Pipeline (`src/techtranslate/pipeline.py`, `src/techtranslate/api/`, `frontend/`)**
   - Connected layout-aware PDF/paragraph ingestion, local ML complexity scoring, jargon detection, and batched dynamic prompt construction (`prompts/guided_translate.txt`, `prompts/guided_batch_translate.txt`, `prompts/guided_outline.txt`) behind FastAPI routes and a React + TypeScript + Tailwind UI — producing downloadable PDF or plain-text translations tailored to general audiences, executives, product managers, or newly onboarded engineers.

---

## Visuals

* **Paragraph Insertion with General Audience example**
![Paragraph Insertion with General Audience example](./checkpoints/application_examples/UI_example.png)
* **HTTP & QUIC Transport documentation example**
![HTTP & QUIC Transport documentation example](./checkpoints/application_examples/HTTP_example.png)
* **PDF Insertion example**
![PDF Insertion example](./checkpoints/application_examples/PDF_upload_example.png)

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

--- 

## Technical Issues

### AI Timeouts
- The VT Arc LLM may timeout after 60 seconds while using the separate paragraph ingestion feature. This is because our application will split up PDFs into paragraphs and make x-number of API calls, with x = number of paragraphs, then append and build the final revision document. Typically using the one-block function resolves the issue, or break the PDF up in half for less context and utilize the paragraph ingestion feature for both halves.

### Maximum Token Usage
- The VT Arc LLM only allows maximum context of 128k tokens, both input and outputs. This places a limitation on our application for composing large PDF documentations at once. If application times out, we ask to please reduce the amount of content given to the LLM, and retry.

---

## Future Work

### Higher-Context LLM Upgrade
- Upgrade from the current VT ARC `gpt-oss-120b` endpoint (128k combined token window) to a higher-capacity LLM with a larger context window and higher output token ceiling. This would allow full multi-chapter ICDs, RFCs, and system specifications to be translated in a single coherent pass with fewer timeouts, less batching overhead, and stronger end-to-end consistency.

### Transformer-Based Complexity Classification
- Replace or augment the 10-feature Ordinal Logistic Regression classifier with a fine-tuned transformer encoder (e.g., DeBERTa or RoBERTa paired with an ordinal regression head). While handcrafted readability and lexical features perform strongly (`90.1%` test accuracy), a transformer's self-attention mechanism retains deep semantic and cross-sentence context—allowing it to recognize conceptual complexity, implicit domain dependencies, and technical nuance even when a passage has low surface-level jargon or short sentences.
