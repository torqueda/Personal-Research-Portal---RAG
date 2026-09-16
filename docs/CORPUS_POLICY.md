# Corpus policy

The corpus exists to answer one research question:

> How reliable is an LLM research assistant for business-analytics work, and which design choices (retrieval, chunking, model, prompt constraints) measurably improve groundedness and usability?

This policy decides what goes into the corpus, how each document is labeled, and how versions are cut. It applies from corpus v2 on. The 16 course documents (v1) stay, with the roles and fixes listed under [Versioning](#versioning).

## Roles and size

| Role | v2 target | What it is |
|---|---|---|
| `core` | 45 of ~64 (~70%) | Evidence the assistant should cite when answering questions about the research question. |
| `adjacent` | 19 of ~64 (~30%) | Deliberate distractors that share vocabulary with the core but should not be cited for it. They make retrieval realistic. |

A version may hold 60–80 documents, with 25–35% of them adjacent.

## Inclusion

A **core** document does at least one of these:

1. Studies LLMs **querying** structured or semi-structured business data: text-to-SQL, table question answering, spreadsheet or BI assistants, data-analysis agents.
2. Studies LLMs **summarizing** business or long-form documents (reports, filings, transcripts), with attention to faithfulness.
3. Studies LLMs **synthesizing** across documents: retrieval-augmented generation, multi-document question answering, report generation, enterprise search.
4. Proposes or evaluates **groundedness and evaluation methods** that apply to such systems: hallucination and faithfulness detection, citation and attribution, LLM-as-judge reliability, abstention and false-premise handling, and statistical practice for evaluations.

An **adjacent** document is topically close but outside that scope:

- About three quarters are LLM or RAG work on another domain or problem (medicine, law, science, code, training data, model architecture, theory).
- About a quarter are business analytics without LLMs (forecasting, experimentation, tabular machine learning).

## Exclusion

- **Dates:** first released before 2023-01-01 or after 2026-12-31. Foundational older work reaches the corpus through the newer papers that discuss it.
- **Sources:** anything not on arXiv or the ACL Anthology. Publisher files can change without notice; S016 is a grandfathered exception and shows why.
- **Format:** not in English, or not a paper (slides, posters, blog posts, HTML-only reports).
- **Extraction:** scanned or image-only PDFs, or any PDF whose ingestion QA verdict is `fix_or_drop` and that can't be fixed.
- **Length:** more than 60 pages, unless the document is central and has no shorter version. Long documents dominate chunk counts and retrieval.
- **Duplicates:** a second version of a document already in the corpus. arXiv and venue versions of one paper count as the same document.
- **Withdrawn** papers.

## Licensing

- The repository stores links, hashes, and metadata only. PDFs and text extracted from them are never committed, whatever their license.
- Each document's license is recorded as listed on its arXiv or ACL Anthology page (for S016, as printed in the PDF). arXiv's non-exclusive license is acceptable because nothing is redistributed.
- Gold labels (Phase 2) quote at most a sentence or two per item, with source and page.

## Manifest and lock

`data/manifest/Corpus.csv` (UTF-8), one row per document:

| Column | Meaning |
|---|---|
| `source_id` | Permanent ID (`S001`, `S002`, …) in order of addition. IDs of removed documents are never reused. |
| `title`, `authors`, `year`, `type`, `venue` | Bibliographic metadata. `year` is the year of the first arXiv version or of publication. |
| `link_or_doi` | `arXiv:<id>v<n>` (pinned version), `acl:<anthology id>`, or `doi:<doi>` |
| `relevance_note` | One sentence on why the document is in. For adjacent documents added from v2 on, also what it could be confused with. |
| `role` | `core` or `adjacent` |
| `corpus_version` | The version that first included the document (`v1` is the course corpus). |
| `license` | SPDX-style ID, e.g. `CC-BY-4.0`, or `arXiv-nonexclusive-distrib-1.0` |
| `added_on` | Date the document entered the corpus |

`data/manifest/corpus.lock.csv`, one row per document: `source_id`, `file`, `bytes`, `sha256`, `url`, `landing_page`, `note`. `make fetch` downloads each `url` to `file` and refuses any file whose sha256 differs.

## Versioning

- A corpus version is the manifest and lock at a git tag (`corpus-v2`, …). Any of these makes a new version:
  - adding, removing, or replacing a document
  - changing text that reaches the prompt, such as a title
- Every benchmark result records the corpus version it ran on.
- Changes to the v1 documents made in v2:
  - `Corpus.csv` was converted from MacRoman to UTF-8, which fixes garbled quotes, dashes, and accents in titles, authors, and notes. S012's title reaches the prompt differently as a result.
  - S016 now points to its publisher's 2026-01-20 reprint, and its venue and license (CC BY-NC-ND 4.0) were corrected.
  - S015's year was corrected from 2026 to 2025.
  - S010, S011, S013, S014, and S016 are labeled `adjacent`.
- The v2 build record, with selection, QA results, and decisions, is in [CORPUS_V2.md](CORPUS_V2.md).

## Quality gates

Before tagging a version, run:

```bash
make fetch ingest chunk index corpus-qa
```

`corpus-qa` runs three checks:

- **`scripts/check_corpus.py`** checks that the manifest and lock agree and that required fields, roles, licenses, and dates follow this policy, with no duplicate IDs, links, titles, files, or hashes. It reports the corpus size and role mix against the targets.
- **`scripts/ingest_report.py`** writes `data/manifest/ingest_report.csv`, covering pages, characters, near-empty pages, tables, glyph errors, and section detection for each document.
  - `fix_or_drop` documents are fixed or removed before tagging.
  - `review` documents (failed section detection, very long) are looked at and either accepted or removed.
- **`scripts/near_duplicates.py`** writes `data/manifest/near_duplicates.csv`, listing chunk pairs with embedding cosine above 0.95. Any `cross_document` pair is resolved before tagging.

## Adding a document

1. Add its manifest row with the next `source_id`.
2. Add a lock row with `source_id`, `file` (`data/raw/<arXiv id>.pdf`), `url` (`https://export.arxiv.org/pdf/<id>v<n>`), and `landing_page`, leaving `bytes` and `sha256` empty.
3. Run `.venv/bin/python scripts/fetch_corpus.py --record-new` to download it and record its size and hash.
4. Run the quality gates.
