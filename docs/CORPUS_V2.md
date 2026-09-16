# Corpus v2 build record

Built 2026-09-15 under [CORPUS_POLICY.md](CORPUS_POLICY.md). This record covers how documents were chosen, what the corpus contains, and the QA decisions made before tagging `corpus-v2`.

## Selection

1. **Policy.** The corpus owner set these parameters:
   - about 64 documents, roughly 30% adjacent
   - sources: arXiv and the ACL Anthology, 2023–2026
   - distractors: mostly LLM work outside business analytics, about a quarter business analytics without LLMs
   - process: candidates proposed by an assistant and approved by the owner
2. **Checks.** 69 candidate arXiv IDs were checked on their abstract pages for title, first-version date, latest version, license, and withdrawal. PDF sizes came from header-only requests.
3. **Approval.** The owner approved 48 recommended documents (34 core, 14 adjacent). The 20 alternates held in reserve weren't needed.
4. **Exclusion.** `2407.17866` (*Financial Statement Analysis with Large Language Models*) was dropped: its authors withdrew it after a co-author found inconsistencies in the data.

Each document's reason for inclusion is its `relevance_note` in `data/manifest/Corpus.csv`.

## Composition

| | Core | Adjacent | Total |
|---|---|---|---|
| v1 (course corpus) | 11 | 5 | 16 |
| Added in v2 | 34 | 14 | 48 |
| **Corpus v2** | **45** | **19** | **64** |

- **Core additions by theme:** querying business data 9, summarizing documents 6, synthesizing across documents (RAG) 8, groundedness and evaluation methods 11.
- **Adjacent additions:** LLM work outside business analytics 9, business analytics without LLMs 5.
- **Size:** 64 PDFs of 5–58 pages (median 20), which make 1,903 chunks under the course chunking settings (1,243 core, 660 adjacent). No document holds more than 4.9% of the chunks. The largest is S018, whose appendix is mostly SQL.
- **Licenses:** 31 arXiv non-exclusive, 26 CC BY 4.0, 4 CC BY-NC-ND 4.0, 2 CC BY-NC-SA 4.0, 1 CC0. None of the PDFs or extracted text is committed.

## Quality gates

Command: `make fetch ingest chunk index corpus-qa`

| Check | Result |
|---|---|
| `scripts/check_corpus.py` | 64 documents, 45 core and 19 adjacent (30%); 0 errors, 0 warnings |
| `scripts/fetch_corpus.py` | 64 of 64 PDFs match their sha256 |
| Ingestion | All 64 documents ingested and chunked, with no glyph errors. Lowest text density is 1,973 characters per page (S004), and no document has more than 3 near-empty pages. |
| `scripts/ingest_report.py` | 53 `ok`, 11 `review`, 0 `fix_or_drop`; none over 60 pages |
| `scripts/near_duplicates.py` | 0 cross-document pairs, 13 same-document pairs, 4 adjacent-chunk pairs |

### Decisions

- **All 11 `review` documents are accepted.** Their text extracts cleanly; only the heading heuristics in `src/chunk.py` fail, in three ways:
  - **Roman-numeral headings** such as "I. Introduction" aren't recognized in S007, S025, and S032. As a side effect, the prompt-time section filter (plan risk #5) doesn't drop their introductions, unlike other papers'.
  - **False headings:** formula lines, table rows, code, or prompt templates are detected as headings in S011, S014, S020, S026, S030, S039, and S063.
  - **Non-standard layout:** in S045 only References is recognized.

  Section labels feed the prompt's evidence headers and the section filter. That makes this a chunking question for the Phase 5 ablations, not a reason to drop documents.
- **Same-document near-duplicates are accepted.** They are repeated prompt templates, SQL, and worked examples in appendices (S018, S019, S033, S044, S014), not duplicated documents.
- **S020's MuPDF warnings** ("could not parse color space") come from figure color data. Its text extraction is unaffected.

## Retrieval smoke test

Five questions run against the new index with the course retrieval settings:

| Question | Top results |
|---|---|
| What failure points do engineers run into when building RAG systems? | S036 (ranks 1–3 and 5), S041 |
| How well do LLMs handle ambiguous questions when translating them into database queries? | S023 (ranks 1–5) |
| How can we measure whether an answer's citations actually support its claims? | S003, S033, S034, S033, S040 |
| When should a language model abstain instead of answering? | S048, S037, S047, S037, S044 |
| Do neural networks beat gradient-boosted trees on tabular data? | S061 (ranks 1–5) |

The citation question ranks S003 above ALCE (S033) and the verifiability audit (S034). This is the kind of confusion the benchmark's retrieval metrics will measure.
