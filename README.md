# Personal Research Portal — Research-Grade RAG

This repository implements a baseline Retrieval-Augmented Generation (RAG) pipeline over a local PDF corpus, with production-minded patterns for reproducibility, logging, traceable citations, and evaluation.

The system ingests PDFs into cleaned text, chunks them, embeds and indexes chunks with FAISS, retrieves top-k evidence chunks for a query, and generates an answer using a local LLM via Ollama. Answers include inline chunk citations (for example, `[S001::c00002]`) and a deterministic `References` section built from the manifest.

---

## The Streamlit portal (what you can do)

The UI is implemented in `src/app/`:

- **Search** (`0_Search.py`): retrieval-only (FAISS top-k chunks)
- **Ask** (`1_Ask.py`): retrieval + generation + citations + logging (threaded)
- **Threads** (`2_Threads.py`): browse past runs by thread; export thread summaries
- **Evaluation** (`3_Evaluation.py`): benchmark leaderboard, paired run comparisons, results by question type, failure causes, and per-question traces; the course's 20-query evaluation is on a second tab
- **Artifacts** (`4_Artifacts.py`): generate and export an evidence table from a logged run
- **Gold Review** (`5_Gold_Review.py`): verify drafted benchmark questions against their source PDF pages, then accept or reject them
- **Answer Grading** (`6_Answer_Grading.py`): grade sampled benchmark answers without seeing the judge's labels, to measure judge agreement

The portal reads/writes local files:
- reads: `data/chunks/chunks.jsonl`, `data/index/*`, `data/manifest/manifest.enriched.csv`
- writes: `logs/query.jsonl`, `logs/eval_summary.csv` (and related logs)
- optional exports: `outputs/` (if you choose “Write …” in the UI)

All of these files are generated locally and ignored by git.

---

## Results

On 94 held-out questions, the tuned configuration (`configs/v2.yaml`) beats the original course pipeline:

| Metric | Baseline | Tuned v2 | Paired difference | p |
|---|---|---|---|---|
| Answer accuracy (LLM judge) | 0.33 | 0.46 | +0.13 [+0.02, +0.24] | 0.042 |
| Key points covered | 0.52 | 0.69 | +0.13 [+0.03, +0.22] | 0.015 |
| Gold quotes retrieved (k = 5) | 0.54 | 0.65 | +0.11 [+0.04, +0.19] | 0.003 |
| MRR | 0.34 | 0.54 | +0.21 [+0.13, +0.29] | <0.001 |
| Answers citing a gold-evidence chunk | 0.42 | 0.66 | +0.22 [+0.10, +0.35] | 0.002 |
| Claims supported by their citations | 0.68 | 0.76 | +0.07 [−0.04, +0.19] | 0.210 |
| Refusals recognized on unanswerable questions | 1 of 11 | 10 of 11 | +0.82 [+0.55, +1.00] | 0.004 |

**v2** = a trust gate that recognizes refusals it used to miss, a MiniLM cross-encoder reranking the top 20 candidates, and `qwen2.5:7b-instruct` generating. It was chosen from 25 single-factor ablations on a 31-question dev split, and answers in a median 23.5 s per question against the baseline's 12.7 s. Almost all of that is the larger generator: reranking adds under half a second.

Synthesis questions gain most (1/15 → 5/15 correct), because reranking is what finally pulls evidence from several papers at once. False-premise questions don't move (3/9 either way): pushing back on a wrong premise is a generation behavior, not a retrieval one.

**Caveats.** The judge was cross-checked by a second model on 50 sampled answers (Cohen's κ = 0.75 on verdicts, 0.66 on claim labels), which also caught a citation-attribution bug, now fixed. The author then reviewed all 50 and agreed with every one, but saw those labels while doing so, so this is confirmation rather than blind validation. Judge-based numbers (accuracy, key points, claim support) stay provisional. Twenty-one metrics were compared without a multiplicity correction, so borderline p-values deserve caution; the retrieval results are the robust ones. See [`docs/AI_ANSWER_REVIEW.md`](docs/AI_ANSWER_REVIEW.md).

Details: [`docs/BENCHMARK_REPORT.md`](docs/BENCHMARK_REPORT.md) · failures: [`docs/FAILURE_GALLERY.md`](docs/FAILURE_GALLERY.md) · harness: [`docs/BENCHMARK.md`](docs/BENCHMARK.md)

---

## Quickstart (fastest way to launch the UI)

### Preconditions (first time only)
1) Create the Python venv + install deps:
```bash
make setup
```

2) Install Ollama and pull the model:

```bash
ollama pull llama3.2
```

3) Download the corpus PDFs and build the local index (required before asking questions in the UI):

```bash
make fetch ingest chunk index
```

The PDFs are not committed: `make fetch` downloads them from arXiv and the publisher and checks each file's sha256 against `data/manifest/corpus.lock.csv`.

4) Launch the portal

```bash
make streamlit
```

Then open the local Streamlit URL printed in your terminal.

If Streamlit asks for an onboarding email the first time you run it, you can just press Enter (blank) and continue.

## Typical UI workflow (what to click)

* Search: try keywords / phrases, verify retrieval quality and relevant sources.

* Ask: ask a question; the system retrieves top-k evidence and generates a cited answer.

* Threads: review saved runs grouped by thread_id; export the thread summary.

* Artifacts: pick a run → generate an evidence table → export as Markdown/CSV/PDF.

* Evaluation: run the evaluation set and inspect metrics + representative failures.

---

## What this RAG does (pipeline behavior)

Given a question, the pipeline:

1. Retrieves the top-k most similar chunks from the corpus (FAISS vector search over sentence-transformer embeddings).
2. Generates an answer using a local model (`llama3.2`) constrained to the retrieved evidence snippets.
3. Validates citations: if the model cites chunk IDs not in the retrieved set, the system refuses to answer rather than invent citations.
4. Adds structured references: it appends a `References:` section containing the source metadata from the manifest for cited sources (references are constructed by the program, not generated by the model).

All runs are logged to `logs/` (queries, retrieved chunks, prompt IDs, outputs, and evaluation summaries).

---

## Repository structure

Tracked in git:

* `configs/` — benchmark configurations (`baseline.yaml` is the course pipeline on corpus v2; `ablations/` holds the Phase 5 configs, each changing one factor; `judge.yaml` sets the LLM judge)
* `data/manifest/`
  * `Corpus.csv` — corpus manifest: bibliographic metadata, relevance note, role (core/adjacent), corpus version, license
  * `corpus.lock.csv` — download URL, size, and sha256 for each PDF
  * `ingest_report.csv`, `near_duplicates.csv` — corpus QA reports written by `make corpus-qa`
* `data/eval/queries.jsonl` — evaluation query set (>=20 queries)
* `data/eval/gold_v2_drafts.jsonl` — drafted benchmark questions with verbatim evidence quotes, awaiting review
* `data/eval/gold_v2.jsonl` — the verified gold question set, written by the Gold Review page
* `data/eval/grading_sample.jsonl`, `data/eval/hand_grades.jsonl` — answers sampled for hand grading and your grades (Answer Grading page)
* `docs/CORPUS_POLICY.md` — what goes into the corpus, roles, licensing, versioning, and QA gates
* `docs/CORPUS_V2.md` — how corpus v2 (64 documents) was selected, its composition, and its QA results
* `docs/GOLD_SET.md` — gold question types, targets, item fields, and how to write, validate, and split them
* `docs/BENCHMARK.md` — the benchmark harness: configs, run outputs, caches, and metrics
* `docs/FAILURE_GALLERY.md` — worked examples of how the pipeline fails, one per root cause
* `docs/BENCHMARK_REPORT.md` — the benchmark write-up: what is measured, the baseline, the ablations, and baseline vs. tuned on the held-out split
* `results/baseline_course/` — frozen course-baseline runs, configuration, and environment
* `results/<run_id>/` — benchmark runs: resolved config, environment, per-question records, summary (`make bench`)
* `scripts/fetch_corpus.py` — downloads and verifies the corpus PDFs
* `scripts/check_corpus.py`, `scripts/ingest_report.py`, `scripts/near_duplicates.py` — corpus QA (`make corpus-qa`)
* `scripts/validate_gold.py`, `scripts/split_gold.py`, `scripts/locate_quote.py`, `scripts/fill_evidence_pages.py` — gold-set tools
* `tests/` — tests for the gold-set tools, the Gold Review page, corpus fetching, the benchmark harness, the judge, hand grading, prompt variants, sweeps, and failure analysis (`make test`)
* `src/` — pipeline code
  * `ingest.py`, `chunk.py`, `index.py`, `retrieve.py`, `query.py`, `eval.py` - core pipeline
  * `generators/ollama_local.py` — local generation wrapper
  * `app/Home.py`, `app/pages/*.py` - UI
  * `artifacts/evidence_table.py` - artifacts
  * `gold.py` - gold-set helpers: quote matching, PDF page lookup, item checks
  * `bench/` - benchmark harness: config, index cache, dense/BM25/hybrid retrieval, generation cache, gold-quote mapping, LLM judge (Gemini), hand grading, metrics, statistics, report

Generated locally and ignored by git:

* `data/raw/` — corpus PDFs (`make fetch`)
* `data/processed/` — cleaned extracted text per source (`make ingest`)
* `data/manifest/manifest.enriched.csv` / `.jsonl` — manifest plus file paths, hashes, and page counts (`make ingest`)
* `data/chunks/chunks.jsonl` — chunked corpus (`make chunk`)
* `data/index/` — FAISS index + metadata: `faiss.index`, `chunks_meta.jsonl`, `index_config.json` (`make index`)
* `logs/` — machine-readable logs (ingest/chunk/index/query/eval)
* `outputs/` — exports written from the UI
* `cache/` — benchmark index and generation caches (`make bench`)

The PDFs and the text extracted from them are not committed because several licenses do not allow redistribution (five sources use arXiv's non-exclusive license). Each source's license is listed in `Corpus.csv`.

---

## Requirements

* macOS (tested on Apple M1 Silicon)
* Python 3.12
* Ollama (for local generation)
* A pulled Ollama model (default is `llama3.2`)

---

## 0) Clean checkout checklist

Before running anything, confirm:

* `requirements.txt` exists (dependencies are pinned).
* `Makefile` exists and includes: `setup`, `fetch`, `ingest`, `chunk`, `index`, `query`, `eval`.

A fresh clone has no PDFs, extracted text, chunks, or index. Run `make fetch` before `make ingest`; if `data/raw/` is empty, the ingest step will not produce a meaningful corpus.

---

## 1) Setup Python environment

Create a virtual environment and install dependencies:

```bash
make setup
```

This will create `.venv/` and install pinned packages from `requirements.txt`.

If you need to activate the environment manually:

```bash
source .venv/bin/activate
```

---

## 2) Install and set up Ollama (local LLM)

This project uses Ollama for local generation (no cloud API required). Ollama runs a local model and exposes an HTTP API at `http://localhost:11434`.

Confirm Ollama is installed and available:

```bash
ollama --version
```

Pull the model used by this repo:

```bash
ollama pull llama3.2
```

Optional: verify it responds:

```bash
ollama run llama3.2
```

If you want to use a different Ollama model, you can override it at runtime (see “Asking questions” below).

---

## 3) Build the RAG pipeline

Run the pipeline steps in order.

### A) Fetch the corpus (download PDFs + verify sha256)

```bash
make fetch
```

Outputs:

* `data/raw/*.pdf`, each checked against its sha256 in `data/manifest/corpus.lock.csv`

Files that are already present and match are skipped, so re-running is cheap. To check local copies without downloading anything, run `.venv/bin/python scripts/fetch_corpus.py --verify-only`.

### B) Ingest (PDF → cleaned text + enriched manifest)

```bash
make ingest
```

Outputs:

* `data/processed/` cleaned text files
* `data/manifest/manifest.enriched.csv`
* `logs/ingest.jsonl`

### C) Chunk (section-aware heuristic + overlap)

```bash
make chunk
```

Outputs:

* `data/chunks/chunks.jsonl`
* `logs/chunk.jsonl`

Chunking parameters are defined in `Makefile`:

* `chunk_size_chars = 3200`
* `overlap_chars = 400`

### D) Index (embeddings + FAISS)

```bash
make index
```

Outputs:

* `data/index/faiss.index`
* `data/index/chunks_meta.jsonl`
* `data/index/index_config.json`
* `logs/index.jsonl`

---

## 4) Asking questions

### One-command query

Use the Makefile `query` target:

```bash
make query Q="What is OptiGuide and what problem does it address?"
```

What happens:

* Retrieves top-k chunks (`k=5` by default)
* Generates an answer using Ollama (`llama3.2`)
* Validates citations (refuses if citations are invalid)
* Appends a deterministic `References` section based on the manifest
* Writes a log entry to `logs/query.jsonl`

### Change the local model

Override the default model from the command line:

```bash
make query Q="..." OLLAMA_MODEL=llama3.2
```

(Replace with any model you have pulled via `ollama pull <model>`.)

---

## 5) Run logs and traceability (what to submit)

This repository produces two different categories of logs. Both live in `logs/`, which is local and ignored by git; the frozen course-baseline runs are in `results/baseline_course/`.

### A) Run log (required deliverable: “>= 20 queries with retrieved chunks and outputs”)

The required run log is:

* `logs/query.jsonl`

Each record includes:

* question text
* retrieved chunk IDs, scores, and evidence text snippets
* prompt ID and prompt hash
* generator status and settings
* citation validation results (allowed chunk IDs, cited chunk IDs, valid/invalid citations)
* final answer (including deterministic `References` when applicable)

Important joining note: the evaluation set uses query IDs like `D01`, `S01`, etc., but `logs/query.jsonl` does not currently store that ID. When mapping evaluation rows back to full run traces, join by matching the exact `question` string (or search the question text in `logs/query.jsonl`).

### B) Evaluation summaries (metrics only)

These files contain per-query metrics, not full evidence:

* `logs/eval.jsonl` — metric rows written by the evaluator (id, type, k, counts, precision, coverage proxy, stderr, exit code)
* `logs/eval_summary.csv` — the same metric rows in CSV format

Use these for reporting and aggregate analysis; use `logs/query.jsonl` for evidence and failure-case writeups.

---

## 6) Evaluating the system (>= 20 queries)

This is the course evaluation, kept for comparison with `results/baseline_course/`. To benchmark configurations against the verified gold set, use `make bench` instead (see `docs/BENCHMARK.md`).

The evaluation query set is stored at:

* `data/eval/queries.jsonl`

Run evaluation:

```bash
make eval
```

Outputs:

* `logs/eval.jsonl` — per-query metric rows (not full answers/evidence)
* `logs/eval_summary.csv` — summary metrics per query (CSV)
* `logs/query.jsonl` — full traces for each evaluated query (answers + retrieved evidence)

### Metrics

The evaluation includes:

Groundedness / faithfulness (structural):

* invalid-citation count (must be 0; invalid citations are refused)
* citation coverage proxy: fraction of non-empty output lines containing at least one citation

Additional metric:

* citation precision: fraction of cited chunk IDs that are in the retrieved set

Notes on interpretation:

* Because invalid citations are blocked at runtime, citation precision is expected to be 1.0 for accepted answers; remaining failures are typically “missing citations,” “insufficient evidence retrieved,” or abstentions (“Not found in the corpus.”).
* Coverage proxy is line-based and the output may include a `References` block, which can mechanically reduce the proxy even when substantive claims are correctly cited. Use it as a diagnostic signal, and inspect `logs/query.jsonl` for the actual answer text.

### Artifacts and exports

The portal can export:

* Evidence table (Artifacts page): Markdown / CSV / PDF
* Thread exports (Threads page): thread summary exports

If you choose “Write …” in the UI, files are written to:

* outputs/

### How to inspect failures

1. Open `logs/eval_summary.csv` and identify low-performing queries (for example, low coverage proxy or zero citations).
2. Locate the corresponding full trace in `logs/query.jsonl` by searching for the exact `question` string.
3. Inspect:

   * retrieved evidence snippets
   * whether the system abstained (“Not found in the corpus.”)
   * whether the strict retry was triggered
   * which chunks were cited and validated

---

## Citation behavior and enhancement

This repo implements “Structured citations”:

1. Inline citations in the answer body: `[S###::c#####]` (chunk IDs).
2. Deterministic `References` section appended by the program from `manifest.enriched.csv`, not generated by the model.

Trust gate:

* If the model cites any chunk IDs that were not in the retrieved top-k evidence for that query, the system refuses rather than hallucinate citations.
* If the model produces an answer without valid citations, the system abstains with `Not found in the corpus.` and does not include references.

---

## Makefile targets

Common commands:

```bash
make setup           # create .venv and install deps
make fetch           # download corpus PDFs + verify sha256
make ingest          # parse PDFs -> cleaned text + enriched manifest
make chunk           # chunk cleaned texts -> chunks.jsonl
make index           # embed + build FAISS index
make corpus-qa       # manifest/lock checks, ingestion QA report, near-duplicate chunks
make setup-dev       # also install test dependencies (pytest)
make test            # run the test suite
make bench CONFIG=configs/baseline.yaml SPLIT=dev    # benchmark a config on the gold set
make bench-judge RUN=results/<run_id>              # grade a run with the LLM judge (needs GEMINI_API_KEY)
make grading-sample RUNS="results/<a> results/<b>" # sample judged answers for hand grading
make judge-agreement GRADES=data/eval/ai_grades.jsonl  # compare a set of grades with the judge
make bench-report RUNS="results/<a> results/<b>"    # compare benchmark runs
make bench-leaderboard RUNS="results/*_dev"        # one row per run, with differences from the baseline
make bench-failures RUNS="results/<run_id>"        # root cause for every failed question
make ablations SPLIT=dev                           # run and judge every Phase 5 ablation (re-running resumes)
make query Q="..."   # ask a question
make eval            # run evaluation set
make streamlit       # launch the Phase 3 portal UI
make clean           # remove generated processed + logs (use with care)
```

---

## Notes and troubleshooting

### Ollama is not running

If the Python code cannot reach `http://localhost:11434`, open the Ollama app or run a model once:

```bash
ollama run llama3.2
```

### Fresh corpus / changed PDFs

To add or replace a document, follow "Adding a document" in `docs/CORPUS_POLICY.md` (a manifest row, a lock row, then `scripts/fetch_corpus.py --record-new`), and rebuild with the QA gates:

```bash
make fetch ingest chunk index corpus-qa
```

### Hugging Face warning (unauthenticated)

You may see warnings about unauthenticated Hugging Face requests when sentence-transformers downloads embedding models. This is normal; adding a token is optional and only affects rate limits. The benchmark harness loads its pinned model revisions from the local cache when they are already downloaded, so it does not contact the Hub then.

### Performance tips (Apple Silicon laptops)

* Use smaller `k` for direct queries (5 is usually sufficient) and larger `k` for synthesis queries (7–10).
* Keep the context window at 4096 unless you see truncation. Increasing it can slow generation and increase memory usage.

---

## Reproducibility

* Python dependencies are pinned in `requirements.txt`.
* Corpus PDFs are downloaded by `make fetch` and verified against the sha256 hashes in `data/manifest/corpus.lock.csv`.
* One-command run paths exist via `make fetch`, `make ingest`, `make chunk`, `make index`, `make query`, `make eval`.
* Logs are machine-readable and stored in `logs/`.
* The course baseline (tag `v1.0-course`) is frozen in `results/baseline_course/`: per-question traces, metrics, the configuration, model digests, and the package list.