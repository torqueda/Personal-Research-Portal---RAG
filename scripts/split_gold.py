#!/usr/bin/env python3
"""Assign dev/test splits to gold items, stratified by question type.

Run this once the items exist and before any benchmark run. Items that already have a
split are never moved, so a test item stays a test item. Only items without a split
are assigned, deterministically for a given --seed.

The dev share (default 25%, i.e. 30 of 120) is allocated across types with the
largest-remainder method, so the total matches exactly and every type is represented
in proportion to its size.

Without --write, it prints the assignment and changes nothing.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List

SPLITS = ("dev", "test")


def dev_quotas(type_counts: Dict[str, int], dev_share: float) -> Dict[str, int]:
    total_dev = round(sum(type_counts.values()) * dev_share)
    exact = {t: n * dev_share for t, n in type_counts.items()}
    quotas = {t: math.floor(v) for t, v in exact.items()}
    by_remainder = sorted(exact, key=lambda t: (-(exact[t] - quotas[t]), t))
    for t in by_remainder[: total_dev - sum(quotas.values())]:
        quotas[t] += 1
    return quotas


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gold", default="data/eval/gold_v2.jsonl")
    ap.add_argument("--dev-share", type=float, default=0.25)
    ap.add_argument("--seed", default="gold-v2")
    ap.add_argument("--write", action="store_true", help="Write the assigned splits back to the gold file")
    args = ap.parse_args()

    path = Path(args.gold)
    items: List[Dict] = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    for item in items:
        if item.get("split") not in (None, "", *SPLITS):
            raise SystemExit(f"{item.get('id')}: unknown split {item['split']!r}")

    by_type: Dict[str, List[Dict]] = defaultdict(list)
    for item in items:
        by_type[item["type"]].append(item)
    quotas = dev_quotas({t: len(v) for t, v in by_type.items()}, args.dev_share)

    assigned = 0
    for t in sorted(by_type):
        group = by_type[t]
        dev_now = sum(1 for i in group if i.get("split") == "dev")
        unsplit = sorted((i for i in group if not i.get("split")), key=lambda i: i["id"])
        random.Random(f"{args.seed}:{t}").shuffle(unsplit)
        need = quotas[t] - dev_now
        if need < 0:
            print(f"warning: {t} already has {dev_now} dev items, above its quota of {quotas[t]}; nothing moved", file=sys.stderr)
            need = 0
        for n, item in enumerate(unsplit):
            item["split"] = "dev" if n < need else "test"
            assigned += 1

    counts = Counter((i["type"], i.get("split")) for i in items)
    for t in sorted(by_type):
        print(f"{t:14} dev {counts[(t, 'dev')]:3}  test {counts[(t, 'test')]:3}  (dev quota {quotas[t]})")
    totals = Counter(i.get("split") for i in items)
    print(f"total          dev {totals['dev']:3}  test {totals['test']:3}  ({assigned} newly assigned)")

    if args.write and assigned:
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text("".join(json.dumps(i, ensure_ascii=False) + "\n" for i in items), encoding="utf-8")
        tmp.replace(path)
        print(f"Wrote {path}")
    elif assigned:
        print("Dry run: re-run with --write to save these splits")
    return 0


if __name__ == "__main__":
    sys.exit(main())
