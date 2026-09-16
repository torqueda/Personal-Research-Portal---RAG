"""Tests for scripts/split_gold.py: exact stratified quotas, determinism, and frozen splits."""
import importlib.util
import json
import math
import subprocess
import sys
from collections import Counter
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "split_gold.py"
TARGETS = {"single_fact": 35, "mechanism": 25, "synthesis": 25, "numeric": 10, "unanswerable": 15, "false_premise": 10}

spec = importlib.util.spec_from_file_location("split_gold", SCRIPT)
split_gold = importlib.util.module_from_spec(spec)
spec.loader.exec_module(split_gold)


def write_items(path, items):
    path.write_text("".join(json.dumps(i) + "\n" for i in items), encoding="utf-8")


def read_items(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def synthetic_items():
    items, n = [], 0
    for t, count in TARGETS.items():
        for _ in range(count):
            n += 1
            items.append({"id": f"G{n:03d}", "type": t})
    return items


def test_dev_quotas_hit_the_exact_total_and_stay_proportional():
    quotas = split_gold.dev_quotas(TARGETS, 0.25)
    assert sum(quotas.values()) == 30
    assert all(math.floor(n * 0.25) <= quotas[t] <= math.ceil(n * 0.25) for t, n in TARGETS.items())


def test_split_is_deterministic(tmp_path):
    a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    for path in (a, b):
        write_items(path, synthetic_items())
        subprocess.run([sys.executable, str(SCRIPT), "--gold", str(path), "--write"], check=True, capture_output=True)
    assert read_items(a) == read_items(b)
    assert Counter(i["split"] for i in read_items(a)) == {"dev": 30, "test": 90}


def test_existing_splits_never_move(tmp_path):
    path = tmp_path / "gold.jsonl"
    write_items(path, synthetic_items())
    subprocess.run([sys.executable, str(SCRIPT), "--gold", str(path), "--write"], check=True, capture_output=True)
    before = {i["id"]: i["split"] for i in read_items(path)}

    write_items(path, read_items(path) + [{"id": f"G{121 + k}", "type": "single_fact"} for k in range(4)])
    subprocess.run([sys.executable, str(SCRIPT), "--gold", str(path), "--write"], check=True, capture_output=True)
    after = {i["id"]: i["split"] for i in read_items(path)}

    assert all(after[i] == s for i, s in before.items())
    assert all(after[f"G{121 + k}"] in ("dev", "test") for k in range(4))


def test_dry_run_changes_nothing(tmp_path):
    path = tmp_path / "gold.jsonl"
    write_items(path, synthetic_items())
    original = path.read_text(encoding="utf-8")
    result = subprocess.run([sys.executable, str(SCRIPT), "--gold", str(path)], check=True, capture_output=True, text=True)
    assert "Dry run" in result.stdout
    assert path.read_text(encoding="utf-8") == original
