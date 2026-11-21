# TechTranslate | Build Plan

CS 4824 Machine Learning  •  Fall 2026  •  Team implementation roadmap

Target: working experiment and presentation ready by November 30, 2026; final report and repository finalized for course submission.

## 1. Project objective

Build and evaluate a machine-learning-guided pipeline that converts dense technical descriptions—especially system architecture, existing system documentation, and design proposals—into explanations understandable to nontechnical readers, project managers, executives, clients, and new team members.

TechTranslate must explain what a system does, why it exists, how its major parts interact, what benefits are stated in the source, and which technical terms or limitations matter. The output must not invent system behavior or treat proposed functionality as already deployed.

## 2. Minimum product and experiment

Input: one coherent technical passage or document section (target approximately 150–400 words), extracted from a real source PDF or technical documentation.

Pipeline: PDF/text → clean passage → complexity features → trained 3-class ML model → complexity-guided VT ARC LLM prompt → structured nontechnical explanation.

Control: send the same passage to the same hosted LLM with a generic simplification instruction, using identical output headings and audience. Compare the two outputs on held-out passages.

## 3. Required explanation format

| Section | What the reader should learn |
| --- | --- |
| Purpose | What problem the system addresses and its intended outcome |
| Major components | Which parts matter and each part’s role |
| How it works | The sequence of interactions, without unnecessary implementation jargon |
| Benefits | Only benefits reasonably supported by the source |
| Key terms | Brief explanations of essential acronyms and terminology |
| Limitations / unknowns | Tradeoffs, constraints, and missing details explicitly distinguished |

## 4. Decisions that keep the scope manageable

- Work at passage level; defer full-PDF reasoning, OCR, tables, figures, and equations.
- Train one lightweight classifier first (e.g., scikit-learn logistic regression with readability and terminology features).
- Use one VT ARC hosted LLM for both prompt conditions; no application frontend or database.
- Do not include engineering implementation-time predictions: document reading difficulty is not a reliable effort estimate.
- The original proposal mentioned pretrained model fine-tuning; a lightweight classifier is a scoped change and must not be misreported as fine-tuning. Confirm course expectations if necessary.

## 5. Milestones and required tasks

### Milestone 1 — Freeze scope and data contract

Nov 21–22

- [ ] Agree on low / medium / high complexity rubric based on reader knowledge required.
- [ ] Choose one comparison audience (nontechnical project manager), even though the eventual tool can serve several audiences.
- [ ] Agree on CSV/JSONL schema, passage IDs, source provenance, and output JSON keys.
- [ ] Set up experiment configuration, fixed prompts, and consistent output headings.

### Milestone 2 — Build and label the corpus

Nov 22–24

- [ ] Gather technical system and engineering design sources; retain source links and document names.
- [ ] Use existing PDF extraction and quality filter code; select coherent 150–400 word passages.
- [ ] Target ~60 passages from multiple documents and assign human complexity labels using the shared rubric.
- [ ] Split by source document to avoid leakage; aim for roughly 48 development and 12 held-out test passages, adjusting for data availability.

### Milestone 3 — Train the classifier

Nov 24–26

- [ ] Complete feature extraction: readability, sentence length, acronym/technical term density.
- [ ] Train a simple model; use cross-validation on development examples where feasible.
- [ ] Record accuracy, macro-F1, confusion matrix, errors, and training conditions.
- [ ] Save model artifact and implement text-to-complexity inference.

### Milestone 4 — Implement LLM generation

Nov 24–26

- [ ] Validate VT ARC API access using the official endpoint and one non-sensitive test passage.
- [ ] Keep secrets out of Git; use local environment variables and individually authorized API credentials.
- [ ] Implement a baseline prompt and a complexity-guided prompt with identical structured output fields.
- [ ] Save request parameters, model ID, passage ID, and outputs for reproducibility.

## 6. Integration, evaluation, and handoff

### Milestone 5 — Run controlled experiments | Nov 27–28

- [ ] Connect extraction, model prediction, and both LLM conditions in one script or notebook.
- [ ] Run baseline and guided prompts on the same held-out passages using the same model, settings, and target audience.
- [ ] Calculate readability changes and manually evaluate fidelity, factual support, and reader clarity with a shared scoring rubric.
- [ ] Report individual example comparisons, aggregate results, and cases where complexity guidance does not help.

### Milestone 6 — Final deliverables | Nov 29–Dec 5

- [ ] Prepare two to three clear results figures or tables and one side-by-side demonstration.
- [ ] Finish README with setup, data conventions, run command, dependencies, and limitations.
- [ ] Prepare presentation for the first course date (Dec 1), then finalize the report and repository.
- [ ] Verify a clean setup can reproduce model predictions and the saved evaluation results.

## 7. Evaluation protocol

| Measure | Practical approach |
| --- | --- |
| Complexity prediction | Macro-F1, accuracy, confusion matrix on held-out sources; show class balance. |
| Readability | Flesch–Kincaid grade or Flesch Reading Ease for original and both outputs. |
| Information retention | Human rubric: purpose, components, and interactions preserved (e.g., 1–5). |
| Unsupported claims | Record invented features, benefits, or incorrectly stated deployment status. |
| Understandability | Blind human rating of whether a nontechnical reader can grasp the explanation. |

Evaluation caution: readability alone does not prove faithfulness, and a small dataset limits claims of generalization. If the guided condition does not win, report the finding honestly.

## 8. Reusable repository components

Codex inspection identified existing acquisition/download scripts, PyMuPDF extraction, text quality checks, partial readability features, baseline/guided prompt templates, and readability-shift metrics. Training is currently a placeholder; no corpus, trained model, working ARC client, or integrated evaluation was evidenced. Prioritize connecting and testing these pieces over starting from scratch.

## 9. Data and output contract

Suggested minimum input columns (CSV or JSONL): passage_id, source_document, source_url, text, complexity_label, split. Labels should reflect human judgments, not merely bins of the exact readability feature used for training.

Suggested output record: passage_id, predicted_complexity, audience, method (baseline/guided), model_id, generated explanation fields, evaluation scores. Keep both output methods in the same schema.

## 10. Completion criteria

- [ ] A small documented corpus of cleaned, labeled technical passages exists.
- [ ] A trained ML model predicts three complexity levels from previously unseen passage text.
- [ ] The VT ARC LLM produces a structured explanation for a source passage.
- [ ] The same held-out passages are processed through baseline and guided conditions.
- [ ] Readability and human-reviewed information retention / clarity are evaluated.
- [ ] Results, limitations, runnable source code, README, report, and presentation are complete.

## 11. Explicitly out of scope

Web app, authentication, database, production deployment, custom LLM training, full-document architecture extraction, OCR/diagram interpretation, elaborate MLOps, and implementation-effort estimation. Add extensions only after the controlled experiment works.

## 12. Immediate kickoff sequence

- 1. Freeze schema and complexity rubric before labeling the full dataset.
- 2. Verify extraction on 2–3 actual PDFs and prepare a representative sample.
- 3. Test one VT ARC generation request and confirm structured output.
- 4. Train the smallest working classifier, then integrate end to end.
- 5. Reserve enough time for held-out evaluation and the Dec 1 presentation.
**Project definition of done:** a reproducible, comparative ML experiment—not a production software product.
