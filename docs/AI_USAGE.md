# How AI tools were used

AI tools did three different jobs in this project, and each is kept separate in the record.

| Role | Tool | What it did | Where it is recorded |
|---|---|---|---|
| Coding assistant | Claude Code | Wrote most of the benchmark harness (`src/bench/`), the portal's serving layer (`src/app/pipeline.py`), the tests, and drafts of the docs, working from plans Tomas set and reviewed | Commit history; `DECISIONS.md` |
| Question drafting | Claude Code | Drafted candidate gold questions with verbatim evidence quotes; every accepted question was verified by Tomas against the PDF page on the Gold Review page | `data/eval/gold_v2_drafts.jsonl` (drafted_by), `data/eval/gold_v2.jsonl` (author) |
| Answer judge | Gemini 3.5 Flash-Lite | Grades each benchmark answer against the gold answer and labels each claim's support | `results/<run>/judgments.jsonl`; `configs/judge.yaml` |
| Second reviewer of the judge | GPT-6 (as `codex-ai-review`) | Graded a 50-answer sample blind to the judge's labels (κ = 0.75 on verdicts); found the judge's citation-attribution bug | `data/eval/ai_grades.jsonl`; `docs/AI_ANSWER_REVIEW.md` |
| Human check of the judge | Tomas | Blind grading of a fresh 50-answer held-out sample, system and judge labels hidden | `data/eval/hand_grades.jsonl` (pending) |

## What Tomas decided

<!-- Tomas: fill in, in your own words. Prompts to answer: -->
- The research question, the corpus inclusion policy and the 64 papers:
- The evaluation design (gold set types and quotas, the dev/test split, test touched once, κ ≥ 0.6 bar for judge metrics):
- Which configuration became v2, and why the runner-up lost:
- Keeping MiniLM over bge-reranker-base (see `DECISIONS.md`, 2026-12-07):
- Hosting choices for the public demo:

## What Tomas caught or corrected

<!-- Tomas: fill in. Examples worth listing if they are yours: -->
- Rejected trivial abstract-only synthesis drafts during gold review:
- Noticed quota-driven bias in his own gold review, and switched the judge check to an independent reviewer (`docs/BENCHMARK_REPORT.md`, section 3):
- (anything Claude Code got wrong that you fixed):

## Guard rails

- No AI output is treated as ground truth: gold questions are human-verified; judge numbers are labeled provisional until a blind human check agrees (κ ≥ 0.6).
- AI reviewers' grades never mix with human grades (`ai_grades.jsonl` vs `hand_grades.jsonl`).
- The test split is scored once per finalist; no AI-suggested change is tuned against it.
