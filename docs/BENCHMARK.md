# Benchmark harness

`src/bench/` runs one configuration of the pipeline over the gold question set and writes every question's retrieval, prompt, and answer to `results/<run_id>/`. It replaces `src/eval.py` for benchmarking: models and the index load once per run, results attach to their question, and every run records what produced it.

## Running

```bash
make bench CONFIG=configs/baseline.yaml SPLIT=dev
make bench CONFIG=configs/baseline.yaml SPLIT=dev BENCH_ARGS="--retrieval-only"
make bench-judge RUN=results/<run_id>
make bench-report RUNS="results/<run_a> results/<run_b>"
make ablations SPLIT=dev
```

`make ablations` runs the baseline and every config in `configs/ablations/` one after another, judging each run (`src/bench/sweep.py`). Re-running it skips configs that already have a finished, error-free run with the same config fingerprint, gold file, and split, so an interrupted sweep resumes where it stopped.

Or call the modules directly (`python -m src.bench.run --help`, `python -m src.bench.report --help`). Useful flags:

| Flag | Effect |
|---|---|
| `--split dev\|test\|all` | Which gold items to run. `test`, or `all` on a split gold file, also needs `--allow-test`. Never tune on test. |
| `--gold PATH` | Defaults to `data/eval/gold_v2.jsonl`. While developing you can point it at `data/eval/gold_v2_drafts.jsonl` with `--split all`; those runs are marked unverified. |
| `--ids G001,G002`, `--limit N` | Run a subset. |
| `--retrieval-only` | Skip generation; Ollama isn't needed. Retrieval and evidence-visibility metrics are still computed. |
| `--run-id`, `--results-dir`, `--cache-dir` | Override the output and cache locations. |

Generation needs a running Ollama server (`ollama serve`) with the configured model pulled.

## Configs

A config is YAML over the defaults in `src/bench/config.py`; unknown keys are errors. `configs/baseline.yaml` is the course pipeline on corpus v2, with three documented deviations (a fixed seed and `num_predict`, k fixed at 5, and a pinned embedding revision).

| Section | Settings |
|---|---|
| `corpus` | `version`, `manifest`, `lock`, `processed_dir` |
| `chunking` | `strategy` (`section` = course heuristics, `fixed` = windows across section boundaries), `size_chars`, `overlap_chars`, `min_chars` |
| `embedding` | `model`, `revision` (required commit hash), `query_prefix`, `passage_prefix`, `batch_size` |
| `retrieval` | `method` (`dense`, `bm25`, `hybrid`), `k`, `candidate_k`, `score_filter`, `min_score_ratio`, `min_score_abs_delta`, `lexical_boost`, `rrf_k`, `reranker`, `reranker_revision`, `rerank_candidates` |
| `prompt` | `variant`, `skip_sections`, `max_evidence_chars` (null = whole chunks), `strict_retry` |
| `generation` | `provider`, `model`, `base_url`, `num_ctx`, `num_predict`, `temperature`, `seed`, `timeout_s` |

Each run's summary carries a `config_fingerprint` (all settings) and a `retrieval_fingerprint` (corpus, chunking, embedding, retrieval), so runs that should share retrieval results can be checked.

A config can start from another with `extends: <path relative to this file>` and override only what differs. Each file in `configs/ablations/` extends the baseline this way and changes one factor.

## Prompt variants

`prompt.variant` selects a contract from `src/bench/prompts.py`:

| Variant | What changes |
|---|---|
| `course` | Nothing: the course prompt, strict retry, and trust gate |
| `quote_then_answer` | The model first copies verbatim quotes with their chunk IDs, then answers from them. Citations are checked in the answer part only, and `quote_fidelity` measures how many quotes really appear in the cited evidence. |
| `one_citation_per_claim` | One claim per sentence, each ending with its citation, and no "Cited chunks" list |
| `abstention_fix` | The course prompt, but the trust gate also recognizes numbered or labeled abstentions such as "1) Not found in the corpus." |

Set `prompt.strict_retry: false` to turn off the retry for any variant.

## What a run writes

| File | Contents |
|---|---|
| `config.yaml` | The fully resolved config |
| `environment.json` | Python, platform, RAM, package versions, git commit and dirty flag, `code_sha256` (a hash of the code that produces run results, which identifies it even in an uncommitted tree), embedding revision, index key and corpus hashes, Ollama version and model digest |
| `per_question.jsonl` | One record per question, written as soon as it finishes (see below) |
| `summary.json` | Gold file hash and verification status, counts, metrics with 95% bootstrap CIs, metrics by question type, efficiency |

A `per_question.jsonl` record holds:
- the question's `id`, `type`, `difficulty`, `split`, and `answerable` flag
- `retrieval`: latency, and the top-k chunk IDs with sections and scores
- `evidence`: for each gold quote, the chunk sets that contain it, the rank at which it's fully retrieved, the rank of its document, and whether it's visible in the prompt
- `prompt`: the chunk IDs shown, evidence characters, prompt hash
- `generation`: the answer (plus the raw model output and quote checks for variants that reshape it), abstention and its reason (`model`, `invalid_citations`, `no_valid_citations`), whether the strict retry was used, citations, per-attempt token counts and latency, cache hits, and truncation flags
- `error`: set when the question failed, including a generator failure (never counted as an abstention)

Chunk text isn't stored, so results can be committed without redistributing the corpus.

## Caches

Both caches live under `cache/` (gitignored) and are safe to delete.

- `cache/index/<key>/`: chunks and embeddings, keyed by the hashes of the manifest and every processed text, the chunking settings, and the embedding model, revision, and prefixes.
- `cache/generations/`: one file per call, keyed by the Ollama model digest, the full prompt, and the options (`num_ctx`, `num_predict`, `temperature`, `seed`). Failed calls aren't cached.

## Metrics

Computed per question in `src/bench/metrics.py`, then averaged with 95% bootstrap CIs over questions:

| Metric | Applies to | Definition |
|---|---|---|
| `evidence_recall` | answerable | Share of gold quotes fully inside the top-k chunks |
| `hit`, `all_evidence` | answerable | At least one / every gold quote retrieved |
| `mrr` | answerable | 1 / rank at which the first gold quote is fully retrieved |
| `source_recall` | answerable | Share of gold quotes whose document is in the top k |
| `evidence_indexed` | answerable | Share of gold quotes that some chunk contains (the chunker didn't drop them) |
| `evidence_visible` | answerable | Share of gold quotes that survive the section filter and trimming into the prompt |
| `correct_abstention` | unanswerable | Answered "Not found in the corpus." |
| `false_abstention` | answerable | Answered "Not found in the corpus." |
| `cites_gold_evidence` | answered, answerable | Cites at least one chunk that contains a gold quote |
| `citation_validity` | answers with citations | Cited chunk IDs that were in the prompt |
| `quote_fidelity` | quote-then-answer answers | Share of quotes that really appear in the cited evidence |
| `retry_used` | all generated | Needed the strict retry |

`correct_abstention` is about the trust gate: it counts answers whose wording the gate recognized as an abstention. An answer that declines in its own words ("1. Not found in corpus.") doesn't count, even when it is right; the judge metric `unanswerable_handled` covers that case. The `abstention_fix` prompt variant closes the gap.

Efficiency reports p50/p95/max for retrieval latency, generation latency, prompt tokens, and answer tokens, plus counts of truncated answers and prompts over `num_ctx - num_predict`.

`make bench-report` compares runs on the questions they share: a paired bootstrap CI for each metric's difference and a sign-flip permutation p-value. `make bench-leaderboard RUNS="results/*_dev"` prints one compact row per run instead. Each cell shows the mean and the paired difference from the `baseline` run, with * where the 95% CI excludes 0.

## Judge

`make bench-judge RUN=results/<run_id>` grades a finished run with an LLM judge configured in `configs/judge.yaml`: by default Gemini 3.5 Flash-Lite through the Gemini API, a different model family from the llama and qwen generators.

**Setup.** Export `GEMINI_API_KEY` in your shell, for example in `~/.zshrc`. The key is read from the environment and sent only in the request header; it isn't written to results or caches.

**What gets judged.** Abstentions aren't sent to the judge. Each answered question gets two calls:
1. **Grade:** `correct`, `partial`, or `incorrect` against the gold answer, a covered/not-covered decision for each key point, and, for false-premise questions, whether the answer rejected or corrected the premise. For unanswerable questions, only an answer saying the corpus lacks the information is correct.
2. **Claims:** the answer, without its trailing "Cited chunks" list, is split into atomic claims. Each is labeled `supported`, `partially_supported`, `not_supported`, or `uncited`, using only the text of the chunks cited for it, trimmed as the generator saw it. A citation counts only where it appears inline in the answer, so a trailing "Cited chunks" list attributes nothing and those claims count as `uncited`.

**Guards.**
- The judge's model family must differ from the generator's.
- The gold file and the corpus must still match the run's hashes. `--gold` overrides the gold check.
- Spend is computed from token counts at the configured prices, and a run stops at `max_usd_per_run` (or `--max-usd`).
- Calls are cached in `cache/judgments/`, so a re-run pays only for calls that are missing.

**Outputs.**
- `judgments.jsonl`: per question, the verdict, key-point decisions, rationale, claims, and cost, plus each call's tokens and model version.
- `summary.json`: the judge metrics below, plus a `judge` block with the model, model versions, prompt version, settings, and spend.

**Data sent to Google:** the question, gold answer and key points, the system's answer, and the cited evidence excerpts. The client uses the stateless `generateContent` endpoint; the newer Interactions API stores interactions by default. Google's pricing page says paid-tier content isn't used to improve its products.

| Judge metric | Applies to | Definition |
|---|---|---|
| `accuracy` | answerable | Judged correct; abstentions count as wrong |
| `accuracy_lenient` | answerable | Judged correct or partial |
| `selective_accuracy` | answerable, answered | Judged correct |
| `key_point_coverage` | answerable, answered | Share of gold key points covered |
| `premise_addressed` | false premise, answered | The answer rejected or corrected the premise |
| `unanswerable_handled` | unanswerable | Abstained, or said the corpus lacks the information |
| `supported_claims` | answered | Share of claims their citations support |
| `unsupported_claims` | answered | Share of claims their citations don't support |
| `uncited_claims` | answered | Share of claims without a citation |

## Validating the judge

Judge metrics are reportable only after your hand grades agree with the judge.

1. `make grading-sample RUNS="results/<run_a> results/<run_b>" N=50` adds judged, non-abstaining answers to `data/eval/grading_sample.jsonl`. It takes turns across runs and favors the question type least represented so far.
2. On the portal's **Answer Grading** page, grade each answer:
   - the verdict
   - the key points it covers
   - premise handling
   - a label for each claim

   The judge's verdicts and labels stay hidden. Its claim split is shown so that claim labels line up. Grades are saved to `data/eval/hand_grades.jsonl`.
3. `make judge-agreement` compares your grades with the judge's and writes `results/judge_agreement.json`.
   - **Compared:** verdicts, correct vs. not correct, key points, premise handling, claim labels, and supported vs. not supported.
   - **Reported for each:** the number of paired labels, raw agreement, Cohen's κ, and Scott's π.
   - **Skipped:** grades whose answer or claim split changed since grading. They are counted.

Use judge metrics only if verdict κ ≥ 0.6.

**A second model instead of a human.** The same schema accepts grades from another model; keep them in their own file so the default command can't mistake them for human grades:

```bash
make judge-agreement GRADES=data/eval/ai_grades.jsonl
```

The agreement file records the graders and their `reviewer_type`, and the portal's Evaluation page says which kind of grading a κ came from. Model-to-model agreement is a cross-check, not validation: two models can share a blind spot, and the numbers here show the judge labeling claims more generously than its reviewer. Human grading remains the anchor the bar was written for. A person confirming labels they can already see is weaker still, because agreement can come from anchoring; the page records that case as `confirmed_by` rather than as a grade of its own.

## Failure analysis

`make bench-failures RUNS="results/<run_id>"` gives every failed question one root cause and writes `failures.jsonl` next to the run (`src/bench/failures.py`). Evidence problems are checked first, because they determine what the generator could see. Then come abstention and premise handling, synthesis, claim support, and finally misreading.

| Cause | Meaning |
|---|---|
| `evidence_not_indexed` | No chunk contains the gold quote: a PDF or table extraction error, or a chunk the chunker dropped |
| `retrieval_miss` | No gold document in the top k |
| `right_document_wrong_chunk` | A gold document was retrieved, but not the chunk with the quote |
| `evidence_filtered` | The quote's chunk was retrieved, but the section filter or trimming kept the quote out of the prompt |
| `partial_evidence` | Only some of a multi-source question's evidence reached the prompt |
| `over_abstention` | The evidence was in the prompt, but the system abstained |
| `under_abstention` | Unanswerable, but the system answered |
| `accepted_false_premise` | Answered as if the false premise were true |
| `faulty_synthesis` | A synthesis question with all its evidence in the prompt, answered partly or wrongly |
| `unsupported_claim` | The answer makes claims its citations don't fully support |
| `misread_evidence` | The evidence was in the prompt and the claims are supported, but the answer is still partial or wrong |
| `unjudged` | No usable judgment, so correctness is unknown |
| `run_error` | The question failed to run |

`docs/FAILURE_GALLERY.md` walks through nine worked examples from the dev split, one per cause, with the fix that helped each.

On the portal's **Evaluation** page, the **Benchmark runs** tab shows:
- a leaderboard, a paired comparison of any two runs, and results by question type
- failure causes per run
- a trace of any question: the gold answer and evidence, the retrieved chunks (marked by whether they hold a gold quote and whether they reached the prompt), the answer, and the judge's verdict and claims

## Checked against the course pipeline

With `configs/baseline.yaml`, the harness reproduces the course code on corpus v2: the same 1,903 chunks, identical embedding vectors (maximum absolute difference 0.0), and identical top-5 retrieval. `tests/test_bench.py`, `test_judge.py`, `test_gemini.py`, `test_grading.py`, `test_prompts.py`, `test_sweep.py`, and `test_failures.py` cover config validation, cache keys, chunking, the three retrieval methods, quote mapping, run records, the test-split guard, the generation cache, the statistics, judge prompts and output validation, the Gemini client's request format, caching, and retries, hand-grading sampling, agreement, and the Answer Grading page, prompt variants, config inheritance and sweeps, and failure causes and the Evaluation page.
