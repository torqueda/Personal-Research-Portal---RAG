# How reliable is a local RAG assistant for reading research?

**Status.** A blind human grading of 50 new held-out answers agreed with the judge's verdicts at κ = 0.64, above the 0.6 bar, so judged accuracy and key-point coverage are used, knowing the judge is more lenient than the human. Its claim labels agreed at only κ = 0.34, so claim-support numbers stay provisional (section 3). The retrieval, abstention and citation-validity numbers don't depend on the judge.

## 1. The question

The portal answers questions about a corpus of research papers, with citations, on a laptop. The question this benchmark asks is:

> Which design choices — retrieval, chunking, model, prompt constraints — measurably improve *groundedness*: answers that are correct, supported by the evidence they cite, and absent when the corpus can't support one?

The original system reported zero invalid citations and 1.00 citation precision on 20 queries. Both are structural: they check that cited chunk IDs were retrieved, not that the answer is right or that the cited text supports it. A question in the dev split shows the gap. Asked how many documents and questions were behind the Seven Failure Points study (15,000 and 1,000), the baseline answered "4 documents and 3 questions" and cited a real, retrieved chunk. Perfect structural score, wrong answer.

## 2. What was built

| Piece | What it is |
|---|---|
| **Corpus v2** | 64 papers, 1,903 chunks. Every PDF is pinned by sha256 in `data/manifest/corpus.lock.csv` and fetched on demand, so the corpus is versioned without redistributing it. |
| **Gold set** | 125 human-verified questions in six types, each tied to verbatim quotes with page numbers, split into 31 dev and 94 held-out test questions. Quotes map to chunks at run time, so labels survive re-chunking. |
| **Harness** | `src/bench/`: YAML configs, cached indexes and generations, a pinned embedding revision, recorded Ollama model digests, and a hash of the code that produced each run. It reproduces the course pipeline exactly: same 1,903 chunks, identical vectors, identical top-5 retrieval. |
| **Judge** | Gemini 3.5 Flash-Lite grades correctness against the gold answer and labels every claim against the evidence cited for it. About $0.0012 per question. |

## 3. What is measured, and how far to trust it

**Retrieval** is measured against the gold quotes: the share fully inside the retrieved chunks (`evidence_recall`), whether the right document appeared at all (`source_recall`), the rank of the first hit (`mrr`), and whether the quote survived the section filter and trimming into the prompt (`evidence_visible`).

**Answers** are graded by the judge: correct, partial or incorrect against the gold answer, key-point coverage, and per-claim support (supported, partially supported, not supported, uncited).

**Abstention** is split deliberately. `unanswerable_handled` asks whether the answer declined; `correct_abstention` asks whether the system's own trust gate recognized the refusal. The two disagreed in the baseline, which is a finding in itself (section 5).

Every mean carries a 95% bootstrap CI over questions, and configurations are compared on the same questions with a paired bootstrap and a sign-flip permutation test.

**Validation status (2026-12-08): verdicts validated by a blind human grading; claim labels not.** The first check, below, was by a second model; the blind human grading that followed is at the end of this section.

**First check: a second model.** The plan called for 50 blind hand grades. Part-way through them the author noticed a bias in his own earlier gold-set review — accepting or rejecting drafts partly by how close a category was to its quota — and judged the same bias likely to affect answer grading. A second model (GPT-6, as `codex-ai-review`) graded the 50-answer sample instead, blind to the judge's labels; its write-up is `docs/AI_ANSWER_REVIEW.md` and its grades are `data/eval/ai_grades.jsonl`, kept separate from `hand_grades.jsonl`.

| Measure | n | Agreement | Cohen's κ | Scott's π |
|---|---:|---:|---:|---:|
| Answer verdict | 50 | 0.84 | 0.75 | 0.75 |
| Correct vs. other | 50 | 0.90 | 0.79 | 0.79 |
| Key-point coverage | 122 | 0.89 | 0.77 | 0.77 |
| Claim label (four-way) | 100 | 0.79 | 0.66 | 0.66 |
| Supported vs. other | 100 | 0.86 | 0.72 | 0.72 |
| Premise corrected | 9 | 0.78 | 0.57 | 0.55 |

The review earned its keep by finding a real defect: the judge credited claims to chunk IDs that appeared only in an answer's trailing "Cited chunks" list, never inline. That affected 41 claims across 32 answers, concentrated in v2. Attribution now requires an inline citation, and every run was re-judged from cache. The table above is after that fix; the AI review's own table reports the pre-fix judge, where four-way claim agreement was κ = 0.57.

The author then went through all 50 and agreed with every one, which is recorded as `confirmed_by` on each grade. Because those labels were visible during that pass, it is confirmation, not independent validation: agreement can come from anchoring on what is already on screen. Two models agreeing is weaker evidence than a human checking, and they can share blind spots. The judge still labels claims more generously than the reviewer (62 supported out of 100 against 50), which is exactly the direction that would flatter claim-support results. So judge-based numbers here are reported as provisional, and the retrieval, abstention and citation-validity numbers — which don't depend on the judge — carry the argument.

**Second check: blind human grading.** To get a human anchor without the anchoring problem above, the author graded a fresh sample of 50 answers from the two held-out runs (25 baseline, 25 v2), drawn with `make grading-sample-blind` (seed 0). It leaves out all 35 questions in the earlier sample and never repeats a question. The Answer Grading page hid both the judge's labels and which system wrote each answer. Grades are in `data/eval/hand_grades.jsonl`; `results/judge_agreement_blind.json` has the full output.

| Human vs. judge, blind | n | Agreement | Cohen's κ | Scott's π |
|---|---:|---:|---:|---:|
| Answer verdict | 50 | 0.76 | 0.64 | 0.63 |
| Correct vs. other | 50 | 0.86 | 0.72 | 0.71 |
| Key-point coverage | 124 | 0.85 | 0.71 | 0.70 |
| Claim label (four-way) | 94 | 0.60 | 0.34 | 0.29 |
| Supported vs. other | 94 | 0.70 | 0.42 | 0.38 |
| Premise corrected | 7 | 0.71 | 0.36 | 0.30 |

What this shows:
- **Verdicts pass, with a lean.** κ = 0.64 clears the 0.6 bar fixed before grading. Of the 12 verdict disagreements, 11 have the judge more generous (6 answers the human called partial were judged correct, 4 incorrect ones partial). The judge found 24 of 50 correct; the human found 17. The lean is about the same for both systems (baseline 10 vs. 7 of 25, v2 14 vs. 10), so comparisons between configurations hold up better than absolute accuracy does.
- **Claim labels fail, mostly over scope.** Of 38 claim disagreements, 29 are claims the human marked uncited while the judge attached a citation: when a citation closes a passage, the judge carries it back to earlier sentences, and the human did not. The rubric does not settle which reading is right. Of the other 9, 8 have the judge more generous. Either way, claim support stays provisional.
- **Premise checks are too few** (7 false-premise answers) to say anything.
- **A second AI reviewer agrees with the human, not the judge.** Claude graded the same 50 answers from a packet with the system and the judge's labels removed (`data/eval/ai_grades_blind.jsonl`). Against the judge: verdict κ = 0.67, correct-vs-other 0.76, key points 0.75, claim labels 0.33 (`results/ai_judge_agreement_blind.json`). It found 18 answers correct to the judge's 24, so the judge is the outlier on leniency. Against the human: verdict κ = 0.82, claim labels 0.87 (`results/ai_reviewer_agreement_blind.json`). That second number overstates independent agreement: the reviewer had seen the human's free-text notes and the aggregate confusion counts before grading, and it applied the same per-sentence reading of "uncited". Agreement with the judge is unaffected by that exposure.

## 4. The baseline

The course pipeline on corpus v2, on the 31 dev questions (27 answerable, 4 unanswerable):

| Metric | Value |
|---|---|
| Accuracy (judged correct) | 0.41 |
| Accuracy on questions it answered | 0.46 |
| Claims supported by their citations | 0.72 |
| Gold quotes in the retrieved chunks | 0.65 |
| Gold documents retrieved at all | 0.87 |
| MRR | 0.45 |
| False abstention on answerable questions | 0.11 |
| Median time per question | 12.7 s (re-timed on an idle machine; 25.5 s during the sweep) |

By question type: single fact 6/9, mechanism 4/8, numeric 1/2, synthesis 0/5, false premise 0/3.

Two categories fail completely. Synthesis questions need evidence from several papers, and one missing source is enough to sink the answer. False-premise questions ask the system to push back on a premise the corpus contradicts, and the 3B model accepted the premise every time.

17 of the 31 questions failed. By root cause: right document but wrong chunk 7, unsupported claims 4, retrieval miss 2, accepted false premise 2, partial evidence 1, misread evidence 1.

The largest single lever is visible there: retrieval usually finds the right paper (0.87) and often the wrong chunk of it (0.65).

## 5. Ablations on dev

25 configurations, one factor at a time, 5.7 hours of compute and $0.57 of judging. Dev is small, so only large differences clear their CIs.

**Improvements whose 95% CI excludes zero**

| Change | Effect |
|---|---|
| Cross-encoder reranking of the top 20 (MiniLM) | Evidence recall 0.65 → 0.76; bge-reranker-base reaches 0.80 and lifts MRR to 0.71 |
| Trust gate recognizes numbered refusals | Recognized abstentions 0 of 4 → 4 of 4, with no extra false abstentions |

**Consistent, but not significant at this sample size:** dropping the lexical boost raised claim support 0.72 → 0.89 with the same retrieved chunks, only their order changing; the 7–8B generators (qwen2.5, llama3.1) raised accuracy 0.41 → 0.48 and claim support by 0.11 to 0.16, and removed false abstentions entirely. Quote-then-answer, hybrid retrieval and a stronger lexical boost each added 0.07 accuracy.

**Regressions:** 1,200-character chunks and fixed windows cut the evidence reaching the prompt by 0.20 and 0.26; bge-small embeddings cut recall by 0.17; k = 3 and whole-chunk prompts both hurt.

**No effect:** an 8,192-token context — prompts never exceeded 4,096 — and removing the similarity-score filter.

**The abstention finding is narrower than it looks.** The judge marked all four of the baseline's unanswerable answers correct: each began "1. Not found in corpus." The trust gate only recognized the exact string "Not found in the corpus.", so it treated those refusals as answers, appended a References block, and logged them as answered. The content was right; the contract and the metrics were wrong. Instrumentation needs its own tests.

## 6. Baseline vs. tuned on the held-out test split

`configs/v2.yaml` combines three dev winners: the abstention gate fix, MiniLM reranking, and qwen2.5:7b-instruct. It was chosen over a runner-up that dropped the lexical boost instead of reranking (`configs/v2a.yaml`); both reached 0.48 accuracy on dev, but the reranking candidate had two improvements with CIs excluding zero, no false abstentions, and cut right-document-wrong-chunk failures from 7 to 3.

On the 94 held-out questions (83 answerable, 11 unanswerable), each run once, judged by the same judge:

| Metric | Baseline | v2 | Paired difference (95% CI) | p |
|---|---|---|---|---|
| Accuracy (judged correct) | 0.325 | 0.458 | +0.133 [+0.024, +0.241] | 0.042 |
| Accuracy on questions it answered | 0.346 | 0.521 | +0.162 [+0.029, +0.279] | 0.028 |
| Key points covered | 0.522 | 0.688 | +0.126 [+0.029, +0.223] | 0.015 |
| Claims supported by their citations | 0.680 | 0.755 | +0.071 [−0.040, +0.185] | 0.210 |
| Gold quotes retrieved | 0.536 | 0.647 | +0.110 [+0.040, +0.187] | 0.003 |
| MRR | 0.335 | 0.542 | +0.207 [+0.128, +0.287] | <0.001 |
| Gold quotes reaching the prompt | 0.470 | 0.562 | +0.092 [+0.032, +0.159] | 0.006 |
| Answers citing a gold-evidence chunk | 0.423 | 0.658 | +0.221 [+0.103, +0.353] | 0.002 |
| Strict retry needed | 0.117 | 0.011 | −0.106 [−0.181, −0.043] | 0.009 |
| Refusals the gate recognized (of 11) | 1 | 10 | +0.818 [+0.545, +1.000] | 0.004 |
| False abstention on answerable questions | 0.060 | 0.120 | +0.060 [−0.024, +0.157] | 0.305 |

**Accuracy by question type** (correct / answerable):

| Type | Baseline | v2 |
|---|---|---|
| single fact | 8/27 | 11/27 |
| mechanism | 12/24 | 15/24 |
| synthesis | 1/15 | 5/15 |
| numeric | 3/8 | 4/8 |
| false premise | 3/9 | 3/9 |

Synthesis gains most, because reranking is what finally retrieves evidence from several papers at once: synthesis evidence recall rises from 0.167 to 0.478. False-premise questions don't move at all; pushing back on a premise is a generation behavior that better retrieval doesn't fix.

**Failure causes** shift rather than simply shrink (64 failures → 58):

| Cause | Baseline | v2 |
|---|---|---|
| Right document, wrong chunk | 26 | 15 |
| Unsupported claims | 7 | 14 |
| Misread the evidence | 9 | 8 |
| Partial evidence | 7 | 10 |
| Evidence filtered out of the prompt | 5 | 5 |
| Retrieval miss | 3 | 3 |
| Accepted a false premise | 3 | 0 |
| Over-abstention | 2 | 0 |

Fixing retrieval moves failures downstream: with the right chunk in the prompt more often, more of what remains is the generator misusing it. That is the honest shape of the result, and it says where the next effort belongs.

**Cost.** Re-timed on an idle machine under one power setting, on the same ten questions with an empty cache: the baseline answers in a median 12.7 s per question and v2 in 23.5 s, so v2 is about 1.8× slower. Reranking accounts for little of that, taking retrieval from 0.07 s to 0.54 s; the rest is the 7B generator decoding at 12.3 tok/s against the 3B model's 24.6 tok/s. The sweep's wall-clock figures (18.6 vs 60.3 minutes for 94 questions) overstate the gap, because those runs happened under different power states and background load. Judging cost $0.09 per run, prompt sizes are similar (median 1,490 vs 1,500 tokens), and nothing was truncated.

**Why MiniLM over bge-reranker-base.** On the 31 tuning questions bge-reranker-base looked better on retrieval: evidence recall 0.80 vs. 0.76 and MRR 0.71 vs. 0.56. Paired, the recall gap is a single question (+0.04, p = 1.0). The MRR gain is real (+0.15 [+0.06, +0.25], p = 0.013): bge puts the right chunk higher, but both pass the same top 5 to the generator, so higher rank does not reach the answer directly. Downstream, with llama3.2 generating in both runs, bge's answers were no better: accuracy 0.41 vs. 0.48 and key-point coverage 0.57 vs. 0.62, while claim support was higher (0.74 vs. 0.57). None of those differences is significant. bge also costs more. Re-timed on one machine in one session (M1, CPU, mains power, Ollama unloaded; 31 tuning questions × 5 rounds in alternating order, 20 candidates each), MiniLM reranks in a median 0.57 s per question (90th percentile 0.72 s) and bge in 2.16 s (2.62 s): 3.8× slower, with 12× the parameters (278M vs. 22.7M; `results/reranker_timing/20261207-233651.json`, `scripts/time_rerankers.py`). Against v2's median answer time of 23.5 s, that is about 1.6 s, or 7%, so speed alone would not rule bge out. What decided it is that the evidence for bge was one recall question and an MRR gain that did not show up in the answers, and that bge was never tested together with qwen2.5. Choosing between them on the 94 held-out questions would reuse the test set. If bge is worth adopting, it will be scored once as a candidate on a fresh holdout (`DECISIONS.md`).

**How much to believe.** Twenty-one metrics were compared, so borderline p-values around 0.03–0.04 should not be read as strong evidence on their own. The retrieval metrics (p ≤ 0.006) and MRR (p < 0.001) survive any reasonable correction; accuracy and selective accuracy do not, though they point the same way. Claim support improved by 0.07 and did **not** reach significance (p = 0.21), even though it was among the largest gains on dev — a reminder that dev-split winners shrink on held-out data.

## 7. Limitations

- **Small dev split.** 31 questions, of which 4 are unanswerable. Most single-factor differences can't clear a CI; the finalists were chosen on effect size and consistency as much as significance.
- **Many metrics, one test run.** Twenty-one metrics were compared on the test split without a multiplicity correction, so the borderline results (accuracy, selective accuracy) are weaker than their p-values suggest.
- **v2 abstains more often when it shouldn't.** False abstention on answerable questions rose from 0.06 to 0.12 (not significant). The gate fix recognizes refusals, so refusals that were previously recorded as answers now count against coverage.
- **Judge not yet validated.** See section 3.
- **One run per configuration.** Generation is seeded, but latency and any model nondeterminism aren't averaged over repeats.
- **Latency is not comparable across the sweep.** Runs happened under different power states and background load on the same laptop, so per-run latencies in the sweep are not comparable with each other. The two finalists were re-timed together on ten questions with an empty cache, and those are the figures quoted in section 6.
- **Quote-based evidence labels.** A question counts as retrieved only when a chunk contains the gold quote, so an answer supported by a paraphrase elsewhere in the paper scores as a miss.
- **One domain, one reader.** All questions were written and verified by a single person over papers on LLM evaluation and business analytics.
- **Quota bias in the gold set.** Drafts were reviewed in order against per-type targets, and four unanswerable drafts were rejected with the reason that the category target was already met. Later drafts therefore faced a higher bar than earlier ones, independent of their quality. A future revision should review drafts in randomized order with the type quota hidden.
- **The judge's human anchor is one grader on 50 answers.** Verdict agreement (κ = 0.64) is measured against a single person, and the judge is more lenient than that person, so absolute judged accuracy is overstated. Claim labels did not reach agreement (κ = 0.34).

## 8. Reproducing

```bash
make setup-dev && make fetch ingest chunk index corpus-qa
make bench CONFIG=configs/v2.yaml SPLIT=dev
make bench-judge RUN=results/<run_id>          # needs GEMINI_API_KEY
make ablations SPLIT=dev                        # the full sweep, resumable
make bench-leaderboard RUNS="results/*_dev"
```

`docs/BENCHMARK.md` documents the harness, metrics and judge; `docs/FAILURE_GALLERY.md` walks through nine worked failures; `docs/CORPUS_POLICY.md` and `docs/GOLD_SET.md` cover the corpus and the question set.
