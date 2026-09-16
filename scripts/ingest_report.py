#!/usr/bin/env python3
"""Per-document ingestion QA: pages, extracted text, near-empty pages, tables, and section detection.

Run after `make ingest chunk`. Writes data/manifest/ingest_report.csv (counts only, no
document text) and prints the documents that need attention.

Verdicts:
  fix_or_drop  the text is missing, sparse, or garbled; fix the PDF or drop the document
  review       extraction is fine but section detection failed or the document is very long
  ok           nothing to do (`table_heavy` is informational: good material for numeric questions)
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional

import fitz  # PyMuPDF

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.chunk import CANON_HEADINGS, split_into_sections  # noqa: E402

CANONICAL = set(CANON_HEADINGS.values())
NEAR_EMPTY_PAGE_CHARS = 200
BLOCKING_FLAGS = {"missing_text", "no_chunks", "near_empty_pages", "low_text_density", "glyph_errors"}
REVIEW_FLAGS = {"section_detection", "long_document"}
COLUMNS = ["source_id", "role", "corpus_version", "pages", "chars", "chars_per_page", "near_empty_pages",
           "tables", "tables_per_page", "glyph_errors", "headings", "canonical_sections",
           "junk_heading_share", "chunks", "flags", "verdict"]


def is_junk_heading(name: str) -> bool:
    """Headings that are clearly extraction noise: formula lines, sentence fragments, repeated glyphs."""
    s = name.strip()
    if len(s) < 4:
        return True
    letters = sum(c.isalpha() for c in s)
    return (
        letters / len(s) < 0.6
        or s[0].islower()
        or bool(re.search(r"[=|∑∫≤≥∈]", s))
        or len(set(s.lower())) <= 3
    )


def profile(row: Dict[str, str], chunk_counts: Counter, count_tables: bool) -> Dict[str, object]:
    sid = row["source_id"]
    out: Dict[str, object] = {c: "" for c in COLUMNS}
    out.update(source_id=sid, role=row.get("role", ""), corpus_version=row.get("corpus_version", ""))

    pdf = Path(row.get("raw_path") or "")
    text_path = Path(row.get("text_path") or "")
    if not row.get("raw_path") or not pdf.exists() or not row.get("text_path") or not text_path.exists():
        out.update(flags="missing_text", verdict="fix_or_drop")
        return out

    doc = fitz.open(pdf)
    page_texts = [page.get_text("text") for page in doc]
    tables: Optional[int] = sum(len(page.find_tables().tables) for page in doc) if count_tables else None
    pages = doc.page_count
    doc.close()

    text = text_path.read_text(encoding="utf-8")
    raw = "".join(page_texts)
    near_empty = sum(1 for t in page_texts if len(t.strip()) < NEAR_EMPTY_PAGE_CHARS)
    glyph_errors = raw.count("(cid:") + raw.count("�")

    headings = [s["section"] for s in split_into_sections(text) if s["section"] not in ("FrontMatter", "Body")]
    canonical = sorted(CANONICAL & set(headings))
    junk = sum(1 for h in headings if h not in CANONICAL and is_junk_heading(h))
    junk_share = junk / len(headings) if headings else 0.0
    chars_per_page = len(text) / pages if pages else 0.0

    flags: List[str] = []
    if not text.strip():
        flags.append("missing_text")
    if not chunk_counts.get(sid):
        flags.append("no_chunks")
    if pages and near_empty / pages > 0.10:
        flags.append("near_empty_pages")
    if chars_per_page < 800:
        flags.append("low_text_density")
    if glyph_errors > 20:
        flags.append("glyph_errors")
    if tables is not None and pages and tables / pages >= 0.5:
        flags.append("table_heavy")
    if not headings or len(canonical) < 3 or junk_share > 0.25:
        flags.append("section_detection")
    if pages > 60:
        flags.append("long_document")

    if BLOCKING_FLAGS & set(flags):
        verdict = "fix_or_drop"
    elif REVIEW_FLAGS & set(flags):
        verdict = "review"
    else:
        verdict = "ok"

    out.update(
        pages=pages,
        chars=len(text),
        chars_per_page=round(chars_per_page),
        near_empty_pages=near_empty,
        tables="" if tables is None else tables,
        tables_per_page="" if tables is None else round(tables / pages, 2),
        glyph_errors=glyph_errors,
        headings=len(headings),
        canonical_sections=";".join(canonical),
        junk_heading_share=round(junk_share, 2),
        chunks=chunk_counts.get(sid, 0),
        flags=";".join(flags),
        verdict=verdict,
    )
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", default="data/manifest/manifest.enriched.csv", help="Enriched manifest from `make ingest`")
    ap.add_argument("--chunks", default="data/chunks/chunks.jsonl", help="Chunks from `make chunk`")
    ap.add_argument("--out", default="data/manifest/ingest_report.csv")
    ap.add_argument("--no-tables", action="store_true", help="Skip table detection (the slowest check)")
    args = ap.parse_args()

    with open(args.manifest, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    chunk_counts: Counter = Counter()
    if Path(args.chunks).exists():
        with open(args.chunks, encoding="utf-8") as f:
            chunk_counts = Counter(json.loads(line)["source_id"] for line in f if line.strip())

    report = [profile(r, chunk_counts, count_tables=not args.no_tables) for r in rows]

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, lineterminator="\n")
        w.writeheader()
        w.writerows(report)

    verdicts = Counter(r["verdict"] for r in report)
    print(f"{len(report)} documents: " + ", ".join(f"{verdicts.get(v, 0)} {v}" for v in ("ok", "review", "fix_or_drop")))
    for r in report:
        if r["verdict"] != "ok":
            print(f"  {r['source_id']} {r['verdict']}: {r['flags']}")
    print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
