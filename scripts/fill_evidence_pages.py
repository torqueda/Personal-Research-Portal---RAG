#!/usr/bin/env python3
"""Fill in PDF page numbers for evidence quotes that don't have one yet.

Works on the gold file or the drafts file. For each evidence item with a source_id and
a quote but no page, it finds the PDF page where the quote matches best. Quotes that
don't reach --min-ratio anywhere in their source are reported and left without a page.
Without --write, it only reports.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.gold import Corpus, find_page, normalize  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("path", nargs="?", default="data/eval/gold_v2_drafts.jsonl")
    ap.add_argument("--manifest", default="data/manifest/Corpus.csv")
    ap.add_argument("--processed_dir", default="data/processed")
    ap.add_argument("--lock", default="data/manifest/corpus.lock.csv")
    ap.add_argument("--min-ratio", type=float, default=0.9)
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()

    path = Path(args.path)
    items = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    corpus = Corpus(Path(args.manifest), Path(args.processed_dir), Path(args.lock))
    filled, missing = 0, 0

    for item in items:
        for n, ev in enumerate(item.get("evidence") or [], 1):
            if ev.get("page"):
                continue
            sid = ev.get("source_id")
            pages = corpus.pages(sid) if sid in corpus.sources else None
            if not pages:
                print(f"{item.get('id')} evidence {n}: no PDF for {sid}")
                missing += 1
                continue
            page, ratio = find_page(pages, normalize(ev.get("quote", "")), args.min_ratio)
            if page and ratio >= args.min_ratio:
                ev["page"] = page
                filled += 1
            else:
                print(f"{item.get('id')} evidence {n}: quote not found in {sid} (best page {page}, match {ratio:.2f})")
                missing += 1

    print(f"filled {filled} page(s); {missing} quote(s) still without a page")
    if args.write and filled:
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text("".join(json.dumps(i, ensure_ascii=False) + "\n" for i in items), encoding="utf-8")
        tmp.replace(path)
        print(f"Wrote {path}")
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
