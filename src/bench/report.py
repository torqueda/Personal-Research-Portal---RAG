"""Compare benchmark runs: metrics with 95% CIs, paired tests against a baseline run, results by question type, efficiency.

    python -m src.bench.report results/<run_a> results/<run_b> [--baseline results/<run_a>] [--out report.md]
    python -m src.bench.report --leaderboard results/*_dev

The baseline defaults to the run of the `baseline` config, else the first run. Paired tests use only questions both
runs answered without errors. --leaderboard prints one compact row per run, with each metric's difference from the baseline.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml

from src.bench.metrics import ALL_METRICS, question_metrics
from src.bench.stats import paired_comparison

EFFICIENCY_ROWS = ("retrieval_ms", "generation_ms", "prompt_tokens", "answer_tokens")
LEADERBOARD_METRICS = ("accuracy", "selective_accuracy", "supported_claims", "uncited_claims", "evidence_recall",
                       "evidence_visible", "correct_abstention", "false_abstention")


def load_run(path: Path | str) -> Dict[str, Any]:
    path = Path(path)
    if not (path / "summary.json").exists():
        raise SystemExit(f"{path} has no summary.json (unfinished run?)")
    summary = json.loads((path / "summary.json").read_text(encoding="utf-8"))
    records = [json.loads(line) for line in (path / "per_question.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    judgments_path = path / "judgments.jsonl"
    judgments = {}
    if judgments_path.exists():
        lines = judgments_path.read_text(encoding="utf-8").splitlines()
        judgments = {j["id"]: j for j in (json.loads(line) for line in lines if line.strip())}
    config_path = path / "config.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8")) if config_path.exists() else {}
    return {"path": path, "summary": summary, "records": records, "judgments": judgments, "config": config}


def _num(x: Optional[float], digits: int = 3) -> str:
    return "–" if x is None else f"{x:.{digits}f}"


def _estimate(e: Optional[Dict[str, Any]]) -> str:
    if not e or e.get("mean") is None:
        return "–"
    return f"{e['mean']:.3f} [{e['ci_low']:.2f}, {e['ci_high']:.2f}]"


def _table(header: List[str], rows: List[List[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def runs_section(runs: List[Dict[str, Any]]) -> str:
    rows = []
    for n, run in enumerate(runs, 1):
        s = run["summary"]
        gold = s["gold"]
        judge = s.get("judge") or {}
        rows.append([f"R{n}", s["run_id"], s["config"], s["config_fingerprint"], s["mode"], gold["split"],
                     "yes" if gold["verified"] else "**no**", str(s["counts"]["questions"]), str(s["counts"]["errors"]),
                     judge.get("model", "–")])
    return "## Runs\n\n" + _table(["", "run", "config", "fingerprint", "mode", "split", "verified gold", "questions", "errors", "judge"], rows)


def metrics_section(runs: List[Dict[str, Any]]) -> str:
    names = [m for m in ALL_METRICS if any(m in r["summary"]["metrics"] for r in runs)]
    rows = [[m] + [_estimate(r["summary"]["metrics"].get(m)) for r in runs] for m in names]
    return "## Metrics (mean [95% bootstrap CI])\n\n" + _table(["metric"] + [f"R{n}" for n in range(1, len(runs) + 1)], rows)


def paired_table(baseline: Dict[str, Any], other: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], List[str], int]:
    """Per-metric paired differences (other - baseline) on shared, error-free questions, plus warnings and the shared count."""
    base = {r["id"]: (r, question_metrics(r, baseline["judgments"].get(r["id"]))) for r in baseline["records"] if not r.get("error")}
    new = {r["id"]: (r, question_metrics(r, other["judgments"].get(r["id"]))) for r in other["records"] if not r.get("error")}
    shared = sorted(set(base) & set(new))
    notes = []
    if baseline["summary"]["gold"]["sha256"] != other["summary"]["gold"]["sha256"]:
        notes.append("the runs used different gold files")
    changed = [i for i in shared if base[i][0]["question"] != new[i][0]["question"]]
    if changed:
        notes.append(f"{len(changed)} shared IDs have different question text ({', '.join(changed[:5])})")
    judges = {(r["summary"].get("judge") or {}).get("model") for r in (baseline, other)}
    if len(judges) > 1 and None not in judges:
        notes.append("the runs were graded by different judges")
    rows = []
    for m in ALL_METRICS:
        ids = [i for i in shared if m in base[i][1] and m in new[i][1]]
        if ids:
            res = paired_comparison([base[i][1][m] for i in ids], [new[i][1][m] for i in ids])
            rows.append({"metric": m, "n": res["n"], "difference": res["diff"], "ci_low": res["ci_low"], "ci_high": res["ci_high"], "p_value": res["p_value"]})
    return rows, notes, len(shared)


def paired_section(baseline: Dict[str, Any], other: Dict[str, Any], label: str) -> str:
    rows, notes, shared = paired_table(baseline, other)
    text = f"## {label} (paired on {shared} shared questions)\n\n"
    if notes:
        text += "".join(f"> Warning: {n}.\n" for n in notes) + "\n"
    cells = [[r["metric"], str(r["n"]), f"{r['difference']:+.3f}", f"[{r['ci_low']:+.3f}, {r['ci_high']:+.3f}]", _num(r["p_value"])] for r in rows]
    return text + (_table(["metric", "n", "difference", "95% CI", "p (permutation)"], cells) if cells else "No shared metrics.")


def by_type_section(runs: List[Dict[str, Any]], metric: str) -> str:
    types = sorted({t for r in runs for t in r["summary"]["by_type"]})
    rows = []
    for t in types:
        cells = []
        for r in runs:
            e = r["summary"]["by_type"].get(t, {}).get(metric)
            cells.append("–" if not e else f"{e['mean']:.3f} (n={e['n']})")
        rows.append([t] + cells)
    return f"### {metric} by question type\n\n" + _table(["type"] + [f"R{n}" for n in range(1, len(runs) + 1)], rows)


def efficiency_section(runs: List[Dict[str, Any]]) -> str:
    rows = []
    for name in EFFICIENCY_ROWS:
        cells = []
        for r in runs:
            d = r["summary"]["efficiency"][name]
            cells.append("–" if not d["n"] else f"{_num(d['p50'], 0)} / {_num(d['p95'], 0)} / {_num(d['max'], 0)}")
        rows.append([f"{name} (p50 / p95 / max)"] + cells)
    for name in ("answers_truncated", "prompts_over_budget", "generation_calls", "generation_cache_hits"):
        rows.append([name] + [str(r["summary"]["efficiency"][name]) for r in runs])
    return "## Efficiency\n\n" + _table([""] + [f"R{n}" for n in range(1, len(runs) + 1)], rows)


def leaderboard_section(runs: List[Dict[str, Any]], baseline_index: int = 0, metrics: Tuple[str, ...] = LEADERBOARD_METRICS) -> str:
    base = runs[baseline_index]
    shown = [m for m in metrics if any(m in r["summary"]["metrics"] for r in runs)]
    rows = []
    for n, run in enumerate(runs):
        s = run["summary"]
        diffs = {} if n == baseline_index else {d["metric"]: d for d in paired_table(base, run)[0]}
        cells = [s["config"], (run.get("config") or {}).get("description", ""), str(s["counts"]["questions"] - s["counts"]["errors"])]
        for m in shown:
            e = s["metrics"].get(m)
            cell = "–" if not e else f"{e['mean']:.2f}"
            d = diffs.get(m)
            if e and d:
                cell += f" ({d['difference']:+.2f}{'*' if d['ci_low'] > 0 or d['ci_high'] < 0 else ''})"
            cells.append(cell)
        p50 = s["efficiency"]["generation_ms"]["p50"]
        cells.append(_num(None if p50 is None else p50 / 1000, 1))
        rows.append(cells)
    return (f"## Leaderboard vs. {base['summary']['config']}\n\n"
            "Each cell is the mean, with the paired difference from the baseline in parentheses; * marks a 95% CI that excludes 0.\n\n"
            + _table(["config", "description", "questions"] + shown + ["generation p50 (s)"], rows))


def build_report(runs: List[Dict[str, Any]], baseline_index: int = 0) -> str:
    parts = ["# Benchmark report", runs_section(runs), metrics_section(runs)]
    for n, run in enumerate(runs):
        if n != baseline_index:
            parts.append(paired_section(runs[baseline_index], run, f"R{n + 1} vs. R{baseline_index + 1}"))
    parts.append("## By question type")
    for metric in ("evidence_recall", "accuracy", "supported_claims", "false_abstention", "correct_abstention"):
        if any(metric in m for r in runs for m in r["summary"]["by_type"].values()):
            parts.append(by_type_section(runs, metric))
    parts.append(efficiency_section(runs))
    if not all(r["summary"]["gold"]["verified"] for r in runs):
        parts.append("> Runs marked **no** under verified gold include unreviewed draft items; don't report their numbers.")
    return "\n\n".join(parts) + "\n"


def main(argv: Optional[List[str]] = None) -> str:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="results/<run_id> directories")
    ap.add_argument("--baseline", default=None, help="run directory to compare the others against (default: the first)")
    ap.add_argument("--out", default=None, help="write the Markdown report here instead of printing it")
    ap.add_argument("--leaderboard", action="store_true", help="print only a compact leaderboard with differences from the baseline")
    args = ap.parse_args(argv)

    paths = [Path(p) for p in args.runs]
    if args.baseline and Path(args.baseline) not in paths:
        paths.insert(0, Path(args.baseline))
    runs = [load_run(p) for p in paths]
    if args.baseline:
        baseline_index = paths.index(Path(args.baseline))
    else:
        baseline_index = next((n for n, r in enumerate(runs) if r["summary"]["config"] == "baseline"), 0)
    report = leaderboard_section(runs, baseline_index) + "\n" if args.leaderboard else build_report(runs, baseline_index)
    if args.out:
        Path(args.out).write_text(report, encoding="utf-8")
        print(f"wrote {args.out}")
    else:
        print(report)
    return report


if __name__ == "__main__":
    main()
