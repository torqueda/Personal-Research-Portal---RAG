# Decisions

One entry per decision: what was decided, why, what was rejected, and what came of it. Newest first. Earlier
decisions from the benchmark phases are written up in `docs/BENCHMARK_REPORT.md` (section 6 explains why v2 was
chosen over the runner-up `configs/v2a.yaml`).

## 2026-12-07 · Keep MiniLM as the reranker; re-test bge-reranker-base only on a fresh holdout

**Decision.** v2 keeps `cross-encoder/ms-marco-MiniLM-L6-v2`. bge-reranker-base is not swapped in now.

**Why.** On the 31 tuning questions bge-reranker-base had better retrieval numbers (evidence recall 0.80 vs. 0.76,
MRR 0.71 vs. 0.56), but the recall gap is one question. The MRR gain (+0.15, p = 0.013) did not carry through to the
answers: with llama3.2 generating, accuracy was 0.41 vs. 0.48 (not significant). bge was never tested inside v2 with
qwen2.5. Re-timed on one machine in one session, bge reranks in 2.16 s per question against MiniLM's 0.57 s (3.8×)
and has 12× the parameters. That is 7% of v2's answer time, so cost is a secondary reason, not the main one. Choosing
by comparing both on the 94 held-out questions would reuse the test set that the headline numbers rest on.

**Rejected.** Swapping to bge now and re-scoring on the 94 held-out questions (test-set reuse); running both
rerankers on the held-out set "just to see" (same problem).

**Next.** If the switch is worth making, it becomes one candidate scored once on the fresh v3 holdout (polish brief
P1, item 4).

## 2026-12-07 · The portal serves the benchmarked pipeline, not the course pipeline

**Decision.** The Ask and Search pages now run a benchmark config (`configs/v2.yaml` by default, the course
baseline as an option) through the benchmark harness (`src/app/pipeline.py`), instead of the course code in
`src/query.py` with llama3.2 and no reranker.

**Why.** The README reported v2's numbers while the portal ran the baseline. A demo has to be the system that was
measured. Reusing the harness (index cache, retriever, reranker, prompt variant, trust gate) means one code path.

**Rejected.** Porting the reranker and prompt variant into `src/query.py` (two code paths that could drift). Editing
the benchmark code itself: the new code lives in `src/app/`, which the benchmark's code fingerprint excludes, so
earlier runs stay matched to their code.

**Result.** Tested end to end in the browser with local Ollama. `make query` and `make eval` still run the course
pipeline, for comparison with `results/baseline_course/`.

## 2026-12-07 · Hosted demo: a Gemini generator, open-license papers only

**Decision (Tomas).** The public demo is a free Hugging Face Space (Docker, CPU) running v2's retrieval, reranker,
prompt and trust gate, with `gemini-3.1-flash-lite` generating through the Gemini API (`configs/v2_gemini.yaml`), over
the 27 openly licensed papers. The judge stays `gemini-3.5-flash-lite`; the runner refuses a config whose generator is
the judge model. Cost guard rails: the demo's key lives in its own AI Studio project with a monthly spend cap, and the
app stops after 100 questions a day.

**Why.** Free hosting can't run a 7B model through Ollama, and Tomas has Gemini credit already in use for the judge.
3.1 Flash-Lite is the cheaper of the two current Lite models ($0.25 / $1.50 per million tokens vs. $0.30 / $2.50 for
the judge's model), and a test question took 3 s end to end against 78 s locally. The index holds chunk text, and 37
of the 64 papers can't safely go in a public index: 31 under arXiv's non-exclusive license, which doesn't allow
redistribution, and 6 under CC BY-NC licenses (4 NC-ND, 2 NC-SA). A Space has 16 GB of RAM for the embedder and
reranker (Streamlit Community Cloud allows about 1 to 2.7 GB) and can push its usage log to a private dataset, which
survives restarts.

**Rejected.** qwen2.5-7b-instruct through OpenRouter (the benchmarked model, but a new account and key; Tomas preferred
to use his Gemini credit). The judge's own model as generator (a judge grading its own answers). Committing a prebuilt
index (the Space builds it from the pinned PDFs, so nothing derived from the papers is committed to GitHub).

**Known gaps.** The hosted generator is not the benchmarked one, so the demo's answer quality is unmeasured until
`configs/v2_gemini.yaml` is scored on the 31 tuning questions (about $0.10). Judge and generator are both Google
models, so judge scores for that config may favor it; the blind human grades and the second AI reviewer are the check.
Adding the Gemini generator touched `src/bench/generation.py`, `config.py` and `run.py`, so runs from now on carry a
new code fingerprint; every earlier run keeps `dde834dc0e0268e9`, which matches commit aafaff6.

## 2026-12-07 · What the usage log counts

**Decision.** One record per question: total, retrieval and generation latency; cache hit; abstained and why;
whether the first draft failed the citation check; whether the final answer was blocked by it; citation and token
counts; generator errors. Question text only in local mode.

**Why.** These are the three numbers the polish brief asks for (latency, abstention rate, citation-check
failures), split so that a failure the strict retry repaired is visible separately from one that reached the user.
Cached answers are left out of latency percentiles, because a cache hit takes milliseconds.

## 2026-12-07 · Blind human grading on a fresh sample, system hidden

**Decision.** A new 50-answer sample from the two held-out runs (baseline and v2), leaving out all 35 questions that
appear in the earlier review sample, never the same question twice, in shuffled order. The Answer Grading page hides
which system wrote each answer, as well as the judge's labels.

**Why.** The earlier review saw the judge's labels while confirming them, so it can't validate the judge. Hiding the
system also removes the pull to grade v2 more kindly. Leaving out every earlier question, not just earlier answers,
avoids answers whose labels Tomas may remember.

**Result (2026-12-08).** Verdict κ = 0.64 against the judge (agreement 0.76), above the 0.6 bar, so judged accuracy is
used for comparing configurations. The judge is more lenient: 11 of 12 verdict disagreements go its way, and it found
24 of 50 correct against Tomas's 17. Claim labels reached only κ = 0.34, mostly because the judge carries a citation at
the end of a passage back to earlier sentences, so claim support stays provisional. A second AI reviewer (Claude) on
the same 50, blind to system and judge: κ 0.67 against the judge on verdicts and 0.33 on claim labels, the same pattern,
and 18 correct against the judge's 24. Its κ against Tomas (0.82) is not independent, since it had seen his notes.
