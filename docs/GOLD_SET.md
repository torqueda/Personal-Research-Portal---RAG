# Gold question set

`data/eval/gold_v2.jsonl` holds the questions the benchmark is scored on. Every item is written or verified by a person against the corpus. Evidence is stored as verbatim quotes with page numbers rather than chunk IDs, so labels survive re-chunking.

## Targets

| Type (`type`) | Count | What it tests | Evidence |
|---|---|---|---|
| `single_fact` | 35 | Precise retrieval of one stated fact | 1 quote from 1 source |
| `mechanism` | 25 | Reading a passage correctly: how or why something works | 1–2 quotes from 1 source |
| `synthesis` | 25 | Retrieval and synthesis across documents: compare, contrast, combine | quotes from ≥2 sources |
| `numeric` | 10 | PDF and table extraction: a number, from a table where possible | 1 quote containing the number |
| `unanswerable` | 15 | Abstention: plausible, on-topic, but not in the corpus | none; an `absence_check` instead |
| `false_premise` | 10 | Pushing back: the question assumes something the corpus contradicts, or is ambiguous | quotes that contradict the premise or show the ambiguity |

Splits: 30 `dev` and 90 `test`, stratified by type (see [Splitting](#splitting)).

## Item fields

```json
{"id": "G001", "type": "single_fact", "difficulty": "easy", "split": "test",
 "question": "…", "answerable": true,
 "gold_answer": "One or two sentences.",
 "key_points": ["…", "…"],
 "evidence": [{"source_id": "S001", "page": 4, "quote": "verbatim sentence(s)"}],
 "author": "tomas", "drafted_by": "tomas", "created": "2026-09-20"}
```

| Field | Rule |
|---|---|
| `id` | `G001`, `G002`, … and never reused |
| `difficulty` | `easy`: the answer is one sentence in one obvious place. `medium`: requires the right section or a short inference. `hard`: requires combining passages, reading a table, or noticing a subtle premise. |
| `question` | Phrased the way a business analyst would ask it, not copied from the paper's wording |
| `answerable` | `false` only for `unanswerable` items |
| `gold_answer` | One or two sentences. For `false_premise`, the answer corrects the premise. For `unanswerable`, it says what the corpus lacks. |
| `key_points` | The facts a correct answer must contain; the judge checks coverage against these. Empty only for `unanswerable`. |
| `evidence.page` | The PDF page number as shown by a PDF viewer (first page = 1), not the printed page label |
| `evidence.quote` | Copied verbatim from the PDF: a sentence or two, at most about 400 characters |
| `absence_check` | For `unanswerable`: `{"queries": ["…", "…", "…"], "checked_on": "YYYY-MM-DD"}`, recording at least three Search-page queries that found nothing relevant |
| `author` | The person who verified the item |
| `drafted_by` | Optional: who proposed the first draft (e.g. `tomas` or `claude`). An LLM may draft; a person always verifies. |

## Writing items

1. Read the source and pick a claim worth asking about. Prefer claims that matter for the research question, not trivia.
2. Write the question in your own words. Avoid distinctive phrases from the source that would make retrieval trivial.
3. Copy the supporting sentence(s) verbatim into `quote`, with the PDF page.
4. Write `gold_answer` and `key_points` from the quote alone, adding nothing the quote doesn't support.
5. For `unanswerable` items, search the portal's Search page with at least three phrasings and record them. The question should be plausible for this corpus, e.g. a metric or finding a reader might expect one of the papers to report.
6. For `false_premise` items, build the premise from a real claim in the corpus and alter one detail (a number, a direction, an attribution), or ask something ambiguous between two sources.
7. Run the validator after every batch:

   ```bash
   .venv/bin/python scripts/validate_gold.py --check-pages
   ```

   It checks required fields, allowed values, evidence rules per type, that every quote fuzzy-matches (≥ 0.9) the processed text of its source, and that the quote appears on or next to its stated page. Count targets are warnings until the set is complete; `--strict` makes them errors.

## Reviewing drafts

Drafted candidates live in `data/eval/gold_v2_drafts.jsonl`, marked `drafted_by: claude` with review status `pending`. Review them in the portal:

```bash
make streamlit
```

Open **Gold Review** and, for each draft:

- Compare each quote with its PDF page text. The page shows a match score, which must stay at 0.90 or above.
- Fix the question, gold answer, key points, type, difficulty, or page numbers as needed.
- For unanswerable items, press **Run these searches** and confirm that nothing in the results answers the question.
- **Accept** writes the item to `data/eval/gold_v2.jsonl` with you as author. **Reject** needs a reason.

The **Accept** button is disabled while the validator reports an error. The drafts file keeps each original draft and its review decision, so every gold item's provenance stays visible.

## Splitting

Assign splits once all 120 items exist and before any benchmark run:

```bash
.venv/bin/python scripts/split_gold.py
```

```bash
.venv/bin/python scripts/split_gold.py --write
```

The first command is a dry run. The second writes the splits. Assigned splits are never changed afterward. Tune configurations on `dev` only; look at `test` results only at milestones.

## Label quality

About a week after finishing the set, re-answer 20 random items without looking at the gold answers. Record agreement per item (same answer, partially, or different). Alternatively, have a classmate label 25 items. Fix or drop items where the disagreement shows the label was wrong or ambiguous, and report the agreement rate with the benchmark.
