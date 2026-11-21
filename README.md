# TechTranslate

**CS 4824: Machine Learning (Fall 2026) — Virginia Tech**

TechTranslate is an end-to-end machine learning pipeline that translates dense technical documentation (ICDs, engineering specs, API documentation, and research papers) into audience-tailored, understandable outlines while preserving critical technical information.

> See [Machine Learning Project Proposal.pdf](Machine%20Learning%20Project%20Proposal.pdf) for the full project proposal.

## Team
- Ryan Lee
- Prateek Gowdra
- Avi Patel
- Michael Herrera

## Pipeline Overview

1. **Data Collection & Ingestion (`src/techtranslate/ingestion/`)**
   - Gather raw technical documents across ICDs/system specs, CS/engineering research papers, and software/API documentation.
   - Extract clean text & structure from PDFs/HTML/Markdown and apply quality filtering.
   - See [docs/data_acquisition.md](docs/data_acquisition.md) for detailed instructions on downloading raw complex technical documents.
2. **Feature Extraction & Complexity Estimation (`src/techtranslate/features/`, `src/techtranslate/models/`)**
   - Compute linguistic and domain features: readability scores, sentence complexity, technical-term/acronym density, and vocabulary difficulty.
   - Fine-tune a complexity-scoring model on **VT ARC** (`scripts/slurm/`) to estimate technicality and determine the required level of simplification.
3. **Complexity-Guided LLM Rewriting (`src/techtranslate/rewriter/`, `prompts/`)**
   - Condition an LLM on the ML complexity score and target audience profile (product manager, executive, investor, newly onboarded engineer) to produce structured outlines that preserve key technical details.
4. **Evaluation (`src/techtranslate/evaluation/`)**
   - Benchmark the complexity-guided pipeline against a naive baseline LLM prompt (`prompts/baseline_simplify.txt`) across readability, SARI/complexity reduction, information retention, and human comprehension.

## Project Structure

```text
machine-learning-tech-translate/
├── configs/                    # Pipeline, data source, model, and prompt configs
├── data/
│   ├── raw/                    # Downloaded source docs (gitignored; see docs/data_acquisition.md)
│   │   ├── icds_and_specs/     # NASA NTRS ICDs, IETF RFCs, NIST/CCSDS specs
│   │   ├── research_papers/    # arXiv CS/engineering papers
│   │   └── software_docs/      # OpenAPI specs, Kubernetes/Linux/PEP docs
│   ├── extracted/              # Parsed text & document JSON from PDFs/HTML/MD
│   ├── processed/              # Feature tables & train/val/test splits
│   └── references/             # Team-created gold-standard outlines & rubrics
├── docs/
│   └── data_acquisition.md     # How to download and organize raw technical documents
├── notebooks/                  # Exploratory data analysis & prototyping
├── prompts/                    # Baseline and complexity-guided LLM prompt templates
├── scripts/
│   ├── download_docs.py        # CLI entrypoint for raw document acquisition
│   └── slurm/                  # VT ARC Slurm job submission scripts
├── src/techtranslate/
│   ├── ingestion/              # Downloading, PDF extraction, quality filtering
│   ├── features/               # Readability, syntactic, jargon & vocab features
│   ├── models/                 # Complexity model training & inference
│   ├── rewriter/               # Baseline & ML-guided LLM rewriting
│   └── evaluation/             # Complexity, readability & retention metrics
└── tests/                      # Unit tests
```

## Quickstart

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

### Pull an Initial Starter Corpus

```bash
# 1. Preview planned downloads (no network calls)
python3 scripts/download_docs.py --dry-run --limit 5

# 2. Download a quick starter corpus (~5 docs per query/category/repo)
python3 scripts/download_docs.py --limit 5

# 3. Or download specific sources only
python3 scripts/download_docs.py --source nasa_ntrs ietf_rfcs --limit 5
```
