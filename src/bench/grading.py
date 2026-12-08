"""Hand grading to validate the judge: sample judged answers across runs, store blind human grades, and measure agreement.

    python -m src.bench.grading sample results/<run_a> results/<run_b> --n 50
    python -m src.bench.grading agreement --out results/judge_agreement.json

Grades live in data/eval/hand_grades.jsonl, one per (run, question). The Answer Grading page never shows the judge's
verdicts or labels; it shows only the judge's split of the answer into claims, so claim labels can be compared.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import yaml

from src.bench.judge import shown_chunk_text
from src.bench.stats import cohen_kappa, labels_summary, percent_agreement, scott_pi

SAMPLE_PATH = Path("data/eval/grading_sample.jsonl")
GRADES_PATH = Path("data/eval/hand_grades.jsonl")
KAPPA_BAR = 0.6


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    path = Path(path)
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    tmp.replace(path)


def sha8(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:8]


def claims_sha8(judgment: Dict[str, Any]) -> str:
    return sha8("\n".join(c["claim"] for c in judgment.get("claims") or []))


def run_stamp(run_dir: Path) -> float:
    return max((p.stat().st_mtime for p in (Path(run_dir) / n for n in ("summary.json", "judgments.jsonl")) if p.exists()), default=0.0)


def load_run_for_grading(run_dir: Path) -> Dict[str, Any]:
    run_dir = Path(run_dir)
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    gold_path = Path(summary["gold"]["path"])
    return {
        "dir": run_dir,
        "run_id": summary["run_id"],
        "summary": summary,
        "records": {r["id"]: r for r in read_jsonl(run_dir / "per_question.jsonl")},
        "judgments": {j["id"]: j for j in read_jsonl(run_dir / "judgments.jsonl")},
        "gold": {i["id"]: i for i in read_jsonl(gold_path)},
        "gold_changed": not gold_path.exists() or hashlib.sha256(gold_path.read_bytes()).hexdigest() != summary["gold"]["sha256"],
    }


def shown_text(run: Dict[str, Any]) -> Dict[str, str]:
    cfg = yaml.safe_load((run["dir"] / "config.yaml").read_text(encoding="utf-8"))
    environment = json.loads((run["dir"] / "environment.json").read_text(encoding="utf-8"))
    return shown_chunk_text(cfg, environment)


def gradable(run: Dict[str, Any]) -> List[str]:
    """Questions with a usable judgment of an actual answer (abstentions need no grading)."""
    return sorted(qid for qid, j in run["judgments"].items() if not j.get("error") and j["verdict"] != "abstained" and qid in run["records"])


def sample_for_grading(runs: Sequence[Dict[str, Any]], n: int, seed: int = 0, existing: Sequence[Dict[str, Any]] = ()) -> List[Dict[str, Any]]:
    """Append up to n new answers, taking turns across runs and, within a run, the question type least represented so far."""
    taken = {(e["run_id"], e["id"]) for e in existing}
    rng = random.Random(seed)
    pools = []
    for run in runs:
        by_type: Dict[str, List[str]] = defaultdict(list)
        for qid in gradable(run):
            if (run["run_id"], qid) not in taken:
                by_type[run["records"][qid]["type"]].append(qid)
        for qids in by_type.values():
            rng.shuffle(qids)
        pools.append((run, by_type))

    picked: List[Dict[str, Any]] = []
    counts: Counter = Counter(e["type"] for e in existing)
    while len(picked) < n and any(any(q for q in by_type.values()) for _, by_type in pools):
        for run, by_type in pools:
            types = [t for t, qids in by_type.items() if qids]
            if not types or len(picked) >= n:
                continue
            qtype = min(types, key=lambda t: (counts[t], t))
            counts[qtype] += 1
            picked.append({"run_id": run["run_id"], "run_dir": str(run["dir"]), "id": by_type[qtype].pop(), "type": qtype})
    return list(existing) + picked


def blind_sample(runs: Sequence[Dict[str, Any]], n: int, seed: int = 0, seen: Sequence[Dict[str, Any]] = ()) -> List[Dict[str, Any]]:
    """A fresh sample for blind grading: no question that appears in `seen` (any earlier sample), in shuffled order.

    Each entry is marked blind and numbered, so the Answer Grading page can hide which run (system) wrote it.
    Excluding whole questions, not just (run, question) pairs, keeps answers out whose judge labels the grader may
    remember from reviewing another system's answer to the same question.
    """
    used = {e["id"] for e in seen}  # also grows as questions are picked: no question appears twice in the sample
    rng = random.Random(seed)
    pools = []
    for run in runs:
        by_type: Dict[str, List[str]] = defaultdict(list)
        for qid in gradable(run):
            if qid not in used:
                by_type[run["records"][qid]["type"]].append(qid)
        for qids in by_type.values():
            rng.shuffle(qids)
        pools.append((run, by_type))

    # take turns across runs; within a run, the question type least represented so far
    picked: List[Dict[str, Any]] = []
    counts: Counter = Counter()
    while len(picked) < n:
        progress = False
        for run, by_type in pools:
            if len(picked) >= n:
                break
            for qids in by_type.values():
                qids[:] = [q for q in qids if q not in used]
            types = [t for t, qids in by_type.items() if qids]
            if not types:
                continue
            qtype = min(types, key=lambda t: (counts[t], t))
            qid = by_type[qtype].pop()
            used.add(qid)
            counts[qtype] += 1
            picked.append({"run_id": run["run_id"], "run_dir": str(run["dir"]), "id": qid, "type": qtype})
            progress = True
        if not progress:
            break
    random.Random(seed + 1).shuffle(picked)
    return [{**e, "blind": True, "blind_n": i} for i, e in enumerate(picked, start=1)]


def agreement_between(grades: Sequence[Dict[str, Any]], other: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Agreement of two reviewers (e.g. Tomas and the second AI reviewer) on the answers both graded."""
    theirs = {(g["run_id"], g["id"]): g for g in other}
    pairs: Dict[str, tuple] = {name: ([], []) for name in ("verdict", "correct", "key_points", "premise_addressed", "claim_labels", "claim_supported")}
    skipped: Counter = Counter()

    def add(name, a, b):
        pairs[name][0].append(a)
        pairs[name][1].append(b)

    for g in grades:
        o = theirs.get((g["run_id"], g["id"]))
        if o is None:
            skipped["not_in_other"] += 1
            continue
        if o.get("answer_sha8") != g.get("answer_sha8"):
            skipped["answer_changed"] += 1
            continue
        add("verdict", g["verdict"], o["verdict"])
        add("correct", g["verdict"] == "correct", o["verdict"] == "correct")
        if g.get("key_points") and o.get("key_points") and len(g["key_points"]) == len(o["key_points"]):
            for a, b in zip(g["key_points"], o["key_points"]):
                add("key_points", bool(a), bool(b))
        if g.get("premise_addressed") is not None and o.get("premise_addressed") is not None:
            add("premise_addressed", bool(g["premise_addressed"]), bool(o["premise_addressed"]))
        if g.get("claim_labels") and o.get("claim_labels") and g.get("claims_sha8") == o.get("claims_sha8") \
                and len(g["claim_labels"]) == len(o["claim_labels"]):
            for a, b in zip(g["claim_labels"], o["claim_labels"]):
                add("claim_labels", a, b)
                add("claim_supported", a == "supported", b == "supported")

    result: Dict[str, Any] = {"graded": len(grades), "skipped": dict(skipped)}
    for name, (a, b) in pairs.items():
        if a:
            result[name] = {"n": len(a), "percent_agreement": percent_agreement(a, b), "cohen_kappa": cohen_kappa(a, b),
                            "scott_pi": scott_pi(a, b), "human": labels_summary(a), "judge": labels_summary(b)}
    return result


def save_grade(path: Path, grade: Dict[str, Any]) -> None:
    rows = [g for g in read_jsonl(path) if (g["run_id"], g["id"]) != (grade["run_id"], grade["id"])] + [grade]
    write_jsonl(path, sorted(rows, key=lambda g: (g["run_id"], g["id"])))


def merge_grade(previous: Optional[Dict[str, Any]], grade: Dict[str, Any]) -> Dict[str, Any]:
    """Saving over a grade made by another reviewer keeps its provenance.

    An AI grade saved unchanged is recorded as confirmed by the person; changing any label makes it theirs, noting
    whose grade it replaced. Without a previous AI grade the new grade stands on its own.
    """
    if not previous or previous.get("reviewer_type") != "ai":
        return grade
    labels = ("verdict", "key_points", "premise_addressed", "claim_labels")
    if all(previous.get(f) == grade.get(f) for f in labels):
        kept = {k: v for k, v in grade.items() if k not in ("grader", "graded_on")}
        return {**previous, **kept, "confirmed_by": grade["grader"], "confirmed_on": grade["graded_on"]}
    return {**previous, **grade, "reviewer_type": "human", "revised_from": previous.get("grader"), "revised_on": grade["graded_on"]}


def agreement(grades: Sequence[Dict[str, Any]], runs: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """Human vs. judge agreement on verdicts, correct/not, key points, premise handling, and claim labels."""
    pairs: Dict[str, tuple] = {name: ([], []) for name in ("verdict", "correct", "key_points", "premise_addressed", "claim_labels", "claim_supported")}
    skipped: Counter = Counter()

    def add(name, human, machine):
        pairs[name][0].append(human)
        pairs[name][1].append(machine)

    for g in grades:
        j = (runs.get(g["run_id"]) or {}).get("judgments", {}).get(g["id"])
        if not j or j.get("error") or j.get("verdict") == "abstained":
            skipped["no_judgment"] += 1
            continue
        if j.get("answer_sha8") != g.get("answer_sha8"):
            skipped["answer_changed"] += 1
            continue
        add("verdict", g["verdict"], j["verdict"])
        add("correct", g["verdict"] == "correct", j["verdict"] == "correct")
        if g.get("key_points") and j.get("key_points") and len(g["key_points"]) == len(j["key_points"]):
            for h, m in zip(g["key_points"], j["key_points"]):
                add("key_points", bool(h), bool(m))
        if g.get("premise_addressed") is not None and j.get("premise_addressed") is not None:
            add("premise_addressed", bool(g["premise_addressed"]), bool(j["premise_addressed"]))
        if g.get("claim_labels"):
            if g.get("claims_sha8") != claims_sha8(j) or len(g["claim_labels"]) != len(j.get("claims") or []):
                skipped["claims_changed"] += 1
            else:
                for h, c in zip(g["claim_labels"], j["claims"]):
                    add("claim_labels", h, c["label"])
                    add("claim_supported", h == "supported", c["label"] == "supported")

    result: Dict[str, Any] = {"graded": len(grades), "skipped": dict(skipped)}
    for name, (human, machine) in pairs.items():
        if human:
            result[name] = {"n": len(human), "percent_agreement": percent_agreement(human, machine),
                            "cohen_kappa": cohen_kappa(human, machine), "scott_pi": scott_pi(human, machine),
                            "human": labels_summary(human), "judge": labels_summary(machine)}
    return result


def json_safe(value: Any) -> Any:
    if isinstance(value, float) and math.isnan(value):
        return None
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    return value


def main(argv: Optional[List[str]] = None) -> Any:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    s = sub.add_parser("sample", help="add judged answers from runs to the grading sample")
    s.add_argument("runs", nargs="+")
    s.add_argument("--n", type=int, default=50, help="how many new answers to add")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--out", default=str(SAMPLE_PATH))
    a = sub.add_parser("agreement", help="compare hand grades with the judge")
    a.add_argument("--grades", default=str(GRADES_PATH))
    a.add_argument("--out", default=None, help="also write the result as JSON")
    a.add_argument("--against", default=None, help="compare with another reviewer's grades file instead of the judge")
    b = sub.add_parser("blind-sample", help="a fresh sample for blind grading, excluding every question in earlier samples")
    b.add_argument("runs", nargs="+")
    b.add_argument("--n", type=int, default=50)
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--exclude", nargs="*", default=[str(SAMPLE_PATH)], help="earlier sample files whose questions to leave out")
    b.add_argument("--out", default="data/eval/grading_sample_blind.jsonl")
    args = ap.parse_args(argv)

    if args.command == "blind-sample":
        if Path(args.out).exists():
            raise SystemExit(f"{args.out} already exists; a blind sample is drawn once")
        runs = [load_run_for_grading(Path(p)) for p in args.runs]
        seen = [e for path in args.exclude for e in read_jsonl(Path(path))]
        rows = blind_sample(runs, args.n, args.seed, seen)
        write_jsonl(Path(args.out), rows)
        print(f"wrote {args.out}: {len(rows)} answers, {Counter(r['type'] for r in rows)}, {len({e['id'] for e in seen})} earlier questions excluded")
        return rows

    if args.command == "sample":
        runs = [load_run_for_grading(Path(p)) for p in args.runs]
        unjudged = [str(r["dir"]) for r in runs if not r["judgments"]]
        if unjudged:
            raise SystemExit(f"no judgments in {', '.join(unjudged)}; run make bench-judge first")
        existing = read_jsonl(Path(args.out))
        rows = sample_for_grading(runs, args.n, args.seed, existing)
        write_jsonl(Path(args.out), rows)
        print(f"added {len(rows) - len(existing)} answers to {args.out} ({len(rows)} in total)")
        return rows

    grades = read_jsonl(Path(args.grades))
    if not grades:
        raise SystemExit(f"no hand grades in {args.grades}; grade answers on the portal's Answer Grading page first")
    if args.against:
        result = agreement_between(grades, read_jsonl(Path(args.against)))
        result["against"] = args.against
    else:
        runs = {}
        for g in grades:
            if g["run_id"] not in runs:
                runs[g["run_id"]] = load_run_for_grading(Path(g["run_dir"]))
        result = agreement(grades, runs)
    result["grades_path"] = args.grades
    result["graders"] = dict(Counter(g.get("grader", "unknown") for g in grades))
    result["reviewer_types"] = dict(Counter(g.get("reviewer_type", "human") for g in grades))
    print(f"{'label':20s} {'n':>4s} {'agree':>6s} {'kappa':>6s} {'pi':>6s}")
    for name in ("verdict", "correct", "key_points", "premise_addressed", "claim_labels", "claim_supported"):
        if name in result:
            r = result[name]
            print(f"{name:20s} {r['n']:4d} {r['percent_agreement']:6.2f} {r['cohen_kappa']:6.2f} {r['scott_pi']:6.2f}")
    if result["skipped"]:
        print(f"skipped: {result['skipped']}")
    kappa = (result.get("verdict") or {}).get("cohen_kappa")
    if kappa is not None and not math.isnan(kappa):
        print(f"verdict kappa {kappa:.2f} {'meets' if kappa >= KAPPA_BAR else 'is below'} the {KAPPA_BAR} bar for reporting judge metrics")
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(json_safe(result), indent=2), encoding="utf-8")
        print(f"wrote {args.out}")
    return result


if __name__ == "__main__":
    main()
