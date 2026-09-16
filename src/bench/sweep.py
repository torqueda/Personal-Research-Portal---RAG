"""Run a list of benchmark configs one after another and judge each run; configs with a finished matching run are skipped.

    python -m src.bench.sweep configs/baseline.yaml configs/ablations/*.yaml --split dev --judge

A run matches when its config fingerprint, gold file hash, split, and mode are the same and it had no errors, so a
sweep can simply be re-run to resume after an interruption. One config failing doesn't stop the others.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import List, Optional, Tuple

from src.bench import judge as bench_judge
from src.bench import run as bench_run
from src.bench.config import fingerprint, load_config


def _summary(run_dir: Path) -> dict:
    return json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))


def find_run(results_dir: Path, config_fingerprint: str, gold_sha: str, split: str, mode: str = "full") -> Optional[Path]:
    matches = []
    for path in Path(results_dir).glob("*/summary.json"):
        try:
            s = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        gold = s.get("gold") or {}
        if (s.get("config_fingerprint") == config_fingerprint and gold.get("sha256") == gold_sha and gold.get("split") == split
                and s.get("mode") == mode and not gold.get("ids") and not gold.get("limit") and not s["counts"].get("errors")):
            matches.append(path.parent)
    return sorted(matches)[-1] if matches else None


def judged(run_dir: Path, judge_model: str) -> bool:
    s = _summary(run_dir)
    j = s.get("judge") or {}
    return (j.get("model") == judge_model and j.get("prompt_version") == bench_judge.PROMPT_VERSION
            and not j.get("partial") and not s["counts"].get("judge_errors"))


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("configs", nargs="+")
    ap.add_argument("--split", choices=("dev", "test", "all"), default="dev")
    ap.add_argument("--gold", default="data/eval/gold_v2.jsonl")
    ap.add_argument("--allow-test", action="store_true")
    ap.add_argument("--judge", action="store_true", help="judge each run (needs the judge's API key)")
    ap.add_argument("--judge-config", default="configs/judge.yaml")
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--cache-dir", default="cache")
    args = ap.parse_args(argv)

    gold_sha = hashlib.sha256(Path(args.gold).read_bytes()).hexdigest()
    judge_model = bench_judge.load_judge_config(args.judge_config)["model"] if args.judge else None
    done: List[Tuple[str, Path]] = []
    failed: List[Tuple[str, str]] = []
    for n, config in enumerate(args.configs, 1):
        print(f"== [{n}/{len(args.configs)}] {config}", flush=True)
        try:
            cfg = load_config(config)
            run_dir = find_run(Path(args.results_dir), fingerprint(cfg), gold_sha, args.split)
            if run_dir:
                print(f"already ran: {run_dir}", flush=True)
            else:
                run_argv = ["--config", config, "--gold", args.gold, "--split", args.split,
                            "--results-dir", args.results_dir, "--cache-dir", args.cache_dir]
                run_dir = bench_run.main(run_argv + (["--allow-test"] if args.allow_test else []))
            if args.judge and not judged(run_dir, judge_model):
                bench_judge.main([str(run_dir), "--judge-config", args.judge_config, "--cache-dir", args.cache_dir])
            done.append((config, run_dir))
        except (Exception, SystemExit) as e:  # keep going; the summary lists failures
            print(f"FAILED {config}: {e!r}", flush=True)
            failed.append((config, repr(e)))

    print(f"\nsweep: {len(done)} done, {len(failed)} failed")
    for config, run_dir in done:
        print(f"  ok     {config} -> {run_dir}")
    for config, error in failed:
        print(f"  FAILED {config}: {error[:200]}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
