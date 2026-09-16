#!/usr/bin/env python3
"""Validate the gold question set (data/eval/gold_v2.jsonl) against the corpus.

Checks every item for required fields and allowed values, then checks each evidence
quote against its source:
  - the quote must fuzzy-match (ratio >= --min-ratio, default 0.9) the processed text
    of its source (data/processed/<source_id>.txt, from `make ingest`)
  - with --check-pages, the quote must also appear on the stated PDF page (or next to it)

It also reports type, split, and difficulty counts against the targets in the plan.
Missing targets are warnings; with --strict they become errors.

Item schema (one JSON object per line):
  id            "G001"
  type          single_fact | mechanism | synthesis | numeric | unanswerable | false_premise
  difficulty    easy | medium | hard
  split         dev | test (assigned later by scripts/split_gold.py)
  question      the question as a user would ask it
  answerable    true/false (false only for type unanswerable)
  gold_answer   one or two sentences; for unanswerable items, why the corpus can't answer it
  key_points    list of facts a correct answer must contain (may be empty for unanswerable)
  evidence      list of {"source_id": "S001", "page": 4, "quote": "verbatim sentence(s)"}
  absence_check for unanswerable items: {"queries": [...], "checked_on": "YYYY-MM-DD"}
  author        who verified the item
  drafted_by    optional: who proposed the first draft
  created       YYYY-MM-DD
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.gold import SPLIT_TARGETS, TYPE_TARGETS, Corpus, check_item  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gold", default="data/eval/gold_v2.jsonl")
    ap.add_argument("--manifest", default="data/manifest/Corpus.csv")
    ap.add_argument("--processed_dir", default="data/processed")
    ap.add_argument("--lock", default="data/manifest/corpus.lock.csv")
    ap.add_argument("--min-ratio", type=float, default=0.9)
    ap.add_argument("--check-pages", action="store_true", help="Also check each quote against its stated PDF page (slower)")
    ap.add_argument("--strict", action="store_true", help="Treat unmet count targets as errors")
    ap.add_argument("--drafts", action="store_true", help="Validate a drafts file: ids look like D001, author and pages may be empty, no count targets")
    args = ap.parse_args()

    corpus = Corpus(Path(args.manifest), Path(args.processed_dir), Path(args.lock))
    items: List[Dict] = []
    errors: List[str] = []
    warnings: List[str] = []
    with open(args.gold, encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                items.append(json.loads(line))
            except json.JSONDecodeError as e:
                errors.append(f"line {lineno}: invalid JSON ({e})")

    for iid, n in Counter(i.get("id") for i in items).items():
        if n > 1:
            errors.append(f"duplicate id {iid}")
    for pair_q, n in Counter(re.sub(r"\W+", " ", str(i.get("question", "")).lower()).strip() for i in items).items():
        if pair_q and n > 1:
            errors.append(f"duplicate question: {pair_q[:80]}")

    for item in items:
        e, w = check_item(item, corpus, args.min_ratio, args.check_pages, drafts=args.drafts)
        errors += [f"{item.get('id', '?')}: {x}" for x in e]
        warnings += [f"{item.get('id', '?')}: {x}" for x in w]

    unsplit = [str(i.get("id", "?")) for i in items if not i.get("split")]
    if unsplit and not args.drafts:
        (errors if args.strict else warnings).append(f"{len(unsplit)} item(s) have no split yet (run scripts/split_gold.py): {', '.join(unsplit[:10])}")

    types = Counter(i.get("type") for i in items)
    splits = Counter(i.get("split") for i in items)
    target_misses = [f"type {t}: {types.get(t, 0)} of {n}" for t, n in TYPE_TARGETS.items() if types.get(t, 0) != n]
    target_misses += [f"split {s}: {splits.get(s, 0)} of {n}" for s, n in SPLIT_TARGETS.items() if splits.get(s, 0) != n]
    if not args.drafts:
        (errors if args.strict else warnings).extend(f"target not met: {m}" for m in target_misses)

    print(f"{len(items)} items | types {dict(types)} | splits {dict(splits)} | difficulty {dict(Counter(i.get('difficulty') for i in items))}")
    by_split_type = Counter((i.get("split"), i.get("type")) for i in items)
    for s in SPLIT_TARGETS:
        print(f"  {s}: " + ", ".join(f"{t} {by_split_type.get((s, t), 0)}" for t in TYPE_TARGETS))
    for w in warnings:
        print(f"warning: {w}")
    for e in errors:
        print(f"error: {e}", file=sys.stderr)
    print(f"{len(errors)} error(s), {len(warnings)} warning(s)")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
