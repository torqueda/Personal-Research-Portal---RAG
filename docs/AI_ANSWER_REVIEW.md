# Answer grading review — 2026-09-16

Completed the existing 50-answer sample across seven configurations/runs, including dev and held-out test records. Reviewed 122 key points, nine premise decisions, and all 100 claims supplied by the existing claim splitter. Every answer has a rationale in `data/eval/ai_grades.jsonl`.

This is an independent **AI review**, not human validation. Reviewer: `codex-ai-review`. Gemini verdicts, key-point labels, rationales, and claim labels were withheld until all 50 review decisions were saved. The claim text and proposed citation associations were visible, as on the existing grading page. No generators or paid judge APIs were run. No source code, gold labels, benchmark outputs, or existing human grades were changed.

## Results

| Measure | Number | Agreement | Cohen's κ | Scott's π |
|---|---:|---:|---:|---:|
| Answer verdict | 50 | 84.0% | 0.747 | 0.747 |
| Correct versus other | 50 | 90.0% | 0.794 | 0.793 |
| Key-point coverage | 122 | 88.5% | 0.768 | 0.767 |
| Premise corrected | 9 | 77.8% | 0.571 | 0.550 |
| Four-way claim label | 100 | 74.0% | 0.566 | 0.560 |
| Supported versus other | 100 | 82.0% | 0.640 | 0.631 |

Review verdicts: **19 correct, 10 partial, 21 incorrect**. Claim labels: **50 supported, 16 partially supported, 25 not supported, nine uncited**. These are counts from a deliberately stratified, mixed-run sample, not an estimate of the tuned system's overall accuracy. The same question and occasionally the same answer appear in multiple runs, so 50 records are not 50 independent questions.

The verdict agreement exceeds the plan's numerical 0.6 threshold, but **does not satisfy its human-validation requirement**. Neither this review nor agreement with another AI establishes an absolute correctness guarantee. Existing benchmark headline numbers remain unchanged. Claim labels deserve particular attention: Gemini labeled 66 claims supported versus 50 here.

## Findings to act on

1. **Citation attribution errors in the judge.** Sample 40 (`v2b_dev`, G021), sample 42 (`v2_test`, G122), and sample 46 (`g6_qwen25_7b_dev`, G059) contain no inline citations in the answer shown by the grading page. Gemini nevertheless attached source IDs. This review marks those five claims uncited. A source list is not a claim-level citation. G122 additionally invents applicability of TableBench findings to Excel pivot tables.
2. **False-premise contradictions.** Test G023 opens by accepting that GPT-4 matches humans on TableBench, then says it lags behind. Test G029 says Instruct Davinci paraphrased more, then describes greater extractiveness. Neither coherently corrects the premise. G023 was judged correct by Gemini; this review marks it incorrect. Both premise flags disagree with Gemini.
3. **Wrong-paper attribution.** G070 substitutes InsightBench notebooks for Seven Failure Points' investigation; G043 substitutes ExpertQA or PaperQA procedures for DocFinQA code validation. A sentence copied accurately from a different study is not support for its attribution to the requested study.
4. **Incomplete answers can be grounded.** G058 in `v2b_dev` gives the correct 51.5% figure but omits 74.5%. Several G073 answers reject position invariance but omit the explicit long-context-model qualification. These receive partial verdicts under the existing all-key-points rule.
5. **Claim splitting misses consequential assertions.** Sample 41 (baseline test G089) omits the answer's false statement that RAGTruth provides no explicit evaluation method. Sample 17 (boost0 dev G033) omits the cross-paper attribution to SummEdits. Sample 32 (qwen dev G078) assigns c01147 to claims 2–4 although the answer places c01155 after its community-summary sentence. Fixed-split agreement is conditional on this imperfect extraction and cannot measure every answer assertion.

## Grading conventions and limits

Applied the existing Answer Grading rubric. Correct requires every listed key point and no central contradiction. Compound key points require all material parts, so a partial amount or mechanism does not receive a checked box. Meaning-equivalent wording is accepted (e.g. AMBROSIA's template-controlled generation of database structures). False-premise answers must consistently reject or correct the premise. A self-contradictory acceptance followed by a correct detail is incorrect. An honest refusal on an answerable question remains incorrect for end-to-end correctness, while the note distinguishes it from hallucination.

Claims were checked against their cited, generator-visible excerpts only, including the 1,400-character limit. Nearby citations can cover an unambiguous continuation within the same paragraph; a trailing source list alone cannot. Judge-supplied citation associations were retained for fixed-split comparison where plausible, with mismatches noted; absent inline citations were explicitly corrected to uncited. Missing claims were noted rather than silently changing the claim split or hash. Unanswerable verdicts use the existing gold labels; this was not a new corpus-wide absence audit or revalidation of the gold set.

All seven runs' gold and corpus hashes matched. Every answer hash and claim-split length was validated, all 50 sample entries are present exactly once, and the agreement calculation skipped no entries. No tuning was performed on the test items.

## Review in Streamlit

The results use the exact schema accepted by the Answer Grading page, with additional AI-provenance fields. Keep them separate from `hand_grades.jsonl` so the default human-agreement command does not silently treat AI labels as human labels.

From the active repository, launch a separate portal instance with:

```bash
HAND_GRADES_PATH=data/eval/ai_grades.jsonl .venv/bin/python -m streamlit run src/app/Home.py --server.port 8502
```

Open **Answer Grading**, select **graded** or **all**, and the 50 saved verdicts, checkboxes, claim labels, and notes will load. This is a view of AI grades; avoid saving over them as `tomas` unless you have actually reviewed the item. For new human validation, use the normal portal without the environment override.

Machine-readable comparison: `results/ai_judge_agreement.json`. Disagreement details: `results/ai_review_disagreements.jsonl`. The disagreement file includes any differing verdict, key-point, premise, or claim label; an empty list versus null can also appear as a representation difference.

For a short follow-up review, begin with the eight verdict disagreements (sample numbers 7, 8, 17, 20, 32, 38, 41, 49) and the three citation-attribution cases (40, 42, 46). This is a useful diagnostic shortlist, not a substitute for a representative blind human-validation sample.
