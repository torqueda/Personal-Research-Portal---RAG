#!/usr/bin/env python3
"""Time the two candidate rerankers on the same machine, in the same session, on the same inputs.

Both rerank the same 20 dense candidates for each dev-split question (the input v2 gives its reranker). Models load
once, warm up on one question, then run R rounds in alternating order (A B, B A, ...) so drift in machine load or
thermals falls on both. Only the cross-encoder's predict() is timed. Dev questions only: the test split is never used.

    python scripts/time_rerankers.py --rounds 5
writes results/reranker_timing/<timestamp>.json and prints a summary table.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.bench.config import load_config  # noqa: E402
from src.bench.corpus import SentenceTransformerEmbedder, load_or_build_index  # noqa: E402
from src.bench.retrieval import Retriever  # noqa: E402

CANDIDATES = {"minilm": "configs/ablations/rr5_minilm.yaml", "bge": "configs/ablations/rr5_bge_reranker.yaml"}


def power_source() -> str | None:
    try:
        return subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True, timeout=5).stdout.splitlines()[0].strip()
    except Exception:
        return None


def model_size(cross_encoder) -> dict:
    model = cross_encoder.model
    params = sum(p.numel() for p in model.parameters())
    return {"parameters_m": round(params / 1e6, 1), "fp32_mb": round(params * 4 / 2**20)}


def pct(values, q):
    values = sorted(values)
    return values[min(len(values) - 1, int(round(q * (len(values) - 1))))]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--gold", default="data/eval/gold_v2.jsonl")
    ap.add_argument("--out-dir", default="results/reranker_timing")
    args = ap.parse_args()

    items = [json.loads(line) for line in Path(args.gold).read_text(encoding="utf-8").splitlines() if line.strip()]
    questions = [i["question"] for i in items if i.get("split") == "dev"]
    assert questions and not any(i.get("split") == "test" and i["question"] in questions for i in items)

    cfgs = {name: load_config(path) for name, path in CANDIDATES.items()}
    base = cfgs["minilm"]
    embedder = SentenceTransformerEmbedder(base["embedding"]["model"], base["embedding"]["revision"], base["embedding"]["batch_size"])
    bundle = load_or_build_index(base, lambda: embedder)
    # the same 20 dense candidates feed both rerankers
    dense = Retriever({**base["retrieval"], "reranker": None, "k": base["retrieval"]["rerank_candidates"]}, bundle, lambda: embedder)
    candidates = [dense.search(q) for q in questions]

    rerankers, info = {}, {}
    for name, cfg in cfgs.items():
        r = Retriever(cfg["retrieval"], bundle, lambda: embedder)
        started = time.perf_counter()
        ce = r._cross_encoder()
        info[name] = {"model": cfg["retrieval"]["reranker"], "revision": cfg["retrieval"]["reranker_revision"],
                      "load_s": round(time.perf_counter() - started, 2), **model_size(ce)}
        ce.predict([(questions[0], c["text"]) for c in candidates[0]])  # warm-up, not timed
        rerankers[name] = ce

    times = {name: [] for name in rerankers}
    order = list(rerankers)
    for rnd in range(args.rounds):
        for name in (order if rnd % 2 == 0 else order[::-1]):
            ce = rerankers[name]
            for q, cands in zip(questions, candidates):
                pairs = [(q, c["text"]) for c in cands]
                started = time.perf_counter()
                ce.predict(pairs)
                times[name].append((time.perf_counter() - started) * 1000)

    for name, ms in times.items():
        info[name].update(n=len(ms), median_ms=round(statistics.median(ms), 1), p90_ms=round(pct(ms, 0.9), 1), mean_ms=round(statistics.mean(ms), 1))
    import torch

    result = {
        "timed_at": datetime.now(timezone.utc).isoformat(), "questions": len(questions), "split": "dev", "rounds": args.rounds,
        "candidates_per_question": base["retrieval"]["rerank_candidates"],
        "machine": {"platform": platform.platform(), "processor": platform.processor(), "power": power_source(),
                    "torch": torch.__version__, "torch_threads": torch.get_num_threads(), "device": "cpu", "cpu_count": os.cpu_count()},
        "rerankers": info,
        "ratio_median_bge_over_minilm": round(info["bge"]["median_ms"] / info["minilm"]["median_ms"], 2),
    }
    out = Path(args.out_dir) / f"{datetime.now(timezone.utc):%Y%m%d-%H%M%S}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"{'reranker':8s} {'params':>8s} {'load s':>7s} {'median ms':>10s} {'p90 ms':>8s}  (per question, {result['candidates_per_question']} candidates)")
    for name, r in info.items():
        print(f"{name:8s} {r['parameters_m']:7.1f}M {r['load_s']:7.2f} {r['median_ms']:10.1f} {r['p90_ms']:8.1f}")
    print(f"bge / minilm median: {result['ratio_median_bge_over_minilm']}x | {result['machine']['power']} | wrote {out}")


if __name__ == "__main__":
    main()
