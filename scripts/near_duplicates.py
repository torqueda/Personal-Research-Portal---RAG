#!/usr/bin/env python3
"""List chunk pairs whose embeddings are nearly identical (cosine above a threshold).

Run after `make index`. Pairs from different documents usually mean the same text
is in the corpus twice (two versions of a paper, a reprinted section), and one copy
should go. Neighbouring chunks of one document share their overlap, so they are
labeled `adjacent_chunks` and don't hide real duplicates.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List

import faiss
import numpy as np

RELATIONS = ("cross_document", "same_document", "adjacent_chunks")


def read_jsonl(path: Path) -> List[Dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--index_dir", default="data/index")
    ap.add_argument("--out", default="data/manifest/near_duplicates.csv")
    ap.add_argument("--threshold", type=float, default=0.95)
    ap.add_argument("--block", type=int, default=1024, help="Rows per similarity block, to bound memory")
    args = ap.parse_args()

    index_dir = Path(args.index_dir)
    index = faiss.read_index(str(index_dir / "faiss.index"))
    meta = read_jsonl(index_dir / "chunks_meta.jsonl")
    if len(meta) != index.ntotal:
        raise SystemExit(f"{index_dir}: {index.ntotal} vectors but {len(meta)} metadata rows; rebuild with `make index`")

    X = index.reconstruct_n(0, index.ntotal).astype(np.float32)
    X /= np.clip(np.linalg.norm(X, axis=1, keepdims=True), 1e-12, None)

    pairs: List[Dict[str, object]] = []
    for start in range(0, len(X), args.block):
        sims = X[start:start + args.block] @ X.T
        for r, c in zip(*np.nonzero(sims > args.threshold)):
            i, j = start + int(r), int(c)
            if j <= i:
                continue
            a, b = meta[i], meta[j]
            if a["source_id"] != b["source_id"]:
                relation = "cross_document"
            elif j - i == 1:
                relation = "adjacent_chunks"
            else:
                relation = "same_document"
            pairs.append({
                "relation": relation,
                "cosine": round(float(sims[r, c]), 4),
                "chunk_a": a["chunk_id"], "section_a": a.get("section", ""),
                "chunk_b": b["chunk_id"], "section_b": b.get("section", ""),
            })
    pairs.sort(key=lambda p: (RELATIONS.index(p["relation"]), -p["cosine"]))

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["relation", "cosine", "chunk_a", "section_a", "chunk_b", "section_b"], lineterminator="\n")
        w.writeheader()
        w.writerows(pairs)

    counts = Counter(p["relation"] for p in pairs)
    print(f"{len(X)} chunks, cosine > {args.threshold}: " + ", ".join(f"{counts.get(k, 0)} {k}" for k in RELATIONS))
    for p in [p for p in pairs if p["relation"] != "adjacent_chunks"][:20]:
        print(f"  {p['relation']:15} {p['cosine']:.4f}  {p['chunk_a']} ({p['section_a']})  ~  {p['chunk_b']} ({p['section_b']})")
    print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
