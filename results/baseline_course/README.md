# Course baseline (frozen)

The Personal Research Portal as submitted for AI Model Development (Phase 3, March 2026), before any benchmark work. Everything here was extracted from the course-era logs on 2026-09-14 and is never regenerated. Later benchmark runs compare against it.

## Which run is the baseline

Two complete runs of `make eval` over the 20 questions in `data/eval/queries.jsonl` were logged on 2026-03-02. Both used the same model, prompt template, chunks, and index.

| Folder | Logged (UTC) | Code | Role |
|---|---|---|---|
| `final_commit_run/` | 06:17–06:32 | `src/query.py` exactly as committed in "Final Commit" | **Baseline** |
| `report_run/` | 04:38–04:53 | An earlier working version of `src/query.py`, between the "Phase 3 early stages" and "Phase 3 2nd commit" commits | Numbers quoted in the Phase 3 final report |

The traces show the difference:

- **`report_run`:** all 114 retrieved chunks reached the model.
- **`final_commit_run`:** `SKIP_SECTIONS` in `src/query.py` dropped 30 of the 114 (25 Introduction, 5 Related Work) before the prompt was built. The comment above that set says Introduction should *not* be skipped.

Generation is also unseeded at temperature 0.2, so some of the run-to-run difference may be sampling noise.

## Headline numbers

| Metric | `final_commit_run` (baseline) | `report_run` |
|---|---|---|
| Invalid citations (total) | 0 | 0 |
| Citation precision (mean) | 1.00 | 1.00 |
| Citation coverage proxy (mean / median) | 0.24 / 0.15 | 0.24 / 0.18 |
| Cited chunks per answer (mean / median) | 2.00 / 2 | 2.25 / 2 |
| Abstentions | 3: D07, E02, E04 | 3: D05, D07, E04 |
| Strict retries | 3 | 3 |
| Retrieved chunks dropped before the prompt | 30 of 114 | 0 of 114 |
| Prompt chunks cut at 1,400 characters | 54 of 84 | 82 of 114 |

These metrics are structural: they check citation format and validity, not whether an answer is correct. Each run's `summary.json` breaks them down by question type.

## Files

| File | Contents |
|---|---|
| `config.yaml` | The baseline configuration as implemented in the committed code. Descriptive only; no code reads it yet. |
| `environment.json` | Model digests, the embedding-model revision, Python and package versions, and which values were verified or only inferred. |
| `pip-freeze.txt` | Every package in the virtual environment that produced both runs. |
| `<run>/per_question.jsonl` | One record per question: retrieved chunk IDs, sections, and scores; which chunks reached the prompt; each generation attempt; the final answer; citations; metrics. |
| `<run>/eval_summary.csv` | The course evaluator's CSV for that run, without its `stderr` column (model-loading progress bars). |
| `<run>/summary.json` | Totals, overall and by question type. |

## How the files were produced

- **Sources:** `logs/query.jsonl` and `logs/eval.jsonl` as committed in "Final Commit". `report_run/eval_summary.csv` comes from "Phase 3 2nd commit".
- **Checks:** every metric was recomputed from the logged answers and matched the course evaluator's values exactly.
- **Evidence text** was left out because it reproduces the papers. Chunk IDs resolve against `data/chunks/chunks.jsonl`, which `make fetch ingest chunk index` rebuilds.
- **Commit names:** commits are referred to by message because the history was rewritten afterward to remove the corpus PDFs and extracted text. Pre-rewrite SHAs: "Final Commit" `bf2c477`, "Phase 3 2nd commit" `360d1fe`, "Phase 3 early stages" `b0fbe32`.

## Rebuilding the corpus and index

On 2026-09-14, `make fetch ingest chunk index` was run in a fresh directory. It used the 15 arXiv PDFs that `make fetch` downloaded, plus the course copy of S016. The output matched the course artifacts:

- identical extracted text for all 16 sources
- identical 435 chunks (ignoring timestamps)
- a byte-identical FAISS index

S016 is the exception for anyone cloning now:

- **What changed:** its publisher re-issued the PDF on 2026-01-20. The course runs used the 2026-01-15 printing, which can no longer be downloaded.
- **What a clean clone gets:** `data/manifest/corpus.lock.csv` pins the current printing.
- **Effect:** under the course chunking, 14 of S016's 40 chunks change text. Chunk IDs and every other source are unchanged.

Re-running `make eval` will not reproduce these answers exactly, even with that exception set aside:

- The model weights and embedding model are unchanged.
- The Ollama runtime is newer (about 0.17.5 then, 0.31.1 now).
- Generation is unseeded.
