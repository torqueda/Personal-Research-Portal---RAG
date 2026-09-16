#!/usr/bin/env python3
"""Find which corpus document and PDF page a quote comes from, for writing gold evidence.

Examples:
  .venv/bin/python scripts/locate_quote.py "copied sentence from a paper"
  .venv/bin/python scripts/locate_quote.py --source S017 "copied sentence from a paper"

Prints the best-matching documents with their similarity (0-1) and page. When the best
match reaches --min-ratio (default 0.9, the validator's threshold), it also prints an
evidence object to paste into data/eval/gold_v2.jsonl.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.gold import Corpus, best_match, find_page, normalize  # noqa: E402


def piece_hits(quote: str, text: str, k: int = 30) -> int:
    return sum(1 for i in range(0, max(1, len(quote) - k + 1), k // 2) if quote[i:i + k] in text)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("quote")
    ap.add_argument("--source", help="Only search this source_id")
    ap.add_argument("--top", type=int, default=3)
    ap.add_argument("--manifest", default="data/manifest/Corpus.csv")
    ap.add_argument("--processed_dir", default="data/processed")
    ap.add_argument("--lock", default="data/manifest/corpus.lock.csv")
    ap.add_argument("--min-ratio", type=float, default=0.9)
    args = ap.parse_args()

    corpus = Corpus(Path(args.manifest), Path(args.processed_dir), Path(args.lock))
    quote = normalize(args.quote)
    ids = [args.source] if args.source else sorted(corpus.sources)

    # Cheap pre-filter: documents containing verbatim pieces of the quote are scored first.
    ranked: List[Tuple[int, str]] = []
    for sid in ids:
        text = corpus.text(sid)
        if text is not None:
            ranked.append((piece_hits(quote, text), sid))
    ranked.sort(reverse=True)
    if not ranked:
        print("No processed text found; run make ingest first.", file=sys.stderr)
        return 1
    shortlist = [sid for hits, sid in ranked if hits] or [sid for _, sid in ranked]
    if not ranked[0][0]:
        print("No verbatim piece of the quote was found; scoring every document (slow).", file=sys.stderr)

    scored = sorted(((best_match(quote, corpus.text(sid) or ""), sid) for sid in shortlist[: max(args.top, 5)]), reverse=True)
    best_evidence = None
    for ratio, sid in scored[: args.top]:
        pages = corpus.pages(sid)
        page, page_ratio = find_page(pages, quote, args.min_ratio) if pages else (None, 0.0)
        title = corpus.sources[sid]["title"]
        print(f"{sid}  similarity {ratio:.2f}  page {page if page else '?'} (page match {page_ratio:.2f})  {title[:70]}")
        if best_evidence is None and ratio >= args.min_ratio and page:
            best_evidence = {"source_id": sid, "page": page, "quote": args.quote.strip()}

    if best_evidence:
        print("\nEvidence object:")
        print(json.dumps(best_evidence, ensure_ascii=False))
        return 0
    print(f"\nNo document matches at {args.min_ratio} or above; check the quote against the PDF.", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
