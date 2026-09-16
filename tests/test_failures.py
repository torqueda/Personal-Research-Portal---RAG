"""Failure-analysis tests: root-cause rules, the CLI, and the Evaluation page's benchmark tab."""
import json
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from src.bench import failures, judge
from test_bench import corpus  # noqa: F401  (fixture)
from test_judge import FakeJudge, run_dir  # noqa: F401  (fixture)

REPO = Path(__file__).resolve().parents[1]
PAGE = REPO / "src" / "app" / "pages" / "3_Evaluation.py"


def ev(indexed=True, source_rank=1, rank=1, in_prompt=True):
    return {"chunk_sets": [["c"]] if indexed else [], "source_rank": source_rank, "rank": rank, "in_prompt": in_prompt}


def rec(qtype="single_fact", answerable=True, evidence=None, abstained=False, error=None):
    return {"id": "G1", "type": qtype, "answerable": answerable, "evidence": [ev()] if evidence is None else evidence,
            "generation": {"abstained": abstained}, "error": error}


def verdict(v, labels=(), premise=None):
    return {"verdict": v, "claims": [{"label": label} for label in labels], "premise_addressed": premise}


MISSED = dict(source_rank=None, rank=None, in_prompt=False)
CASES = [
    (rec(), verdict("correct", ["supported"]), None),
    (rec(), verdict("correct", ["supported", "not_supported"]), "unsupported_claim"),
    (rec(evidence=[ev(indexed=False, **MISSED)]), verdict("incorrect"), "evidence_not_indexed"),
    (rec(evidence=[ev(**MISSED)]), verdict("incorrect"), "retrieval_miss"),
    (rec(evidence=[ev(rank=None, in_prompt=False)]), verdict("partial"), "right_document_wrong_chunk"),
    (rec(evidence=[ev(in_prompt=False)]), verdict("incorrect"), "evidence_filtered"),
    (rec("synthesis", evidence=[ev(), ev(**MISSED)]), verdict("partial", ["supported"]), "partial_evidence"),
    (rec(abstained=True), verdict("abstained"), "over_abstention"),
    (rec(abstained=True, evidence=[ev(**MISSED)]), verdict("abstained"), "retrieval_miss"),
    (rec("unanswerable", False, evidence=[]), verdict("incorrect", ["not_supported"]), "under_abstention"),
    (rec("unanswerable", False, evidence=[]), verdict("correct"), None),
    (rec("unanswerable", False, evidence=[], abstained=True), verdict("abstained"), None),
    (rec("false_premise"), verdict("incorrect", ["supported"], premise=False), "accepted_false_premise"),
    (rec("synthesis", evidence=[ev(), ev()]), verdict("partial", ["supported"]), "faulty_synthesis"),
    (rec(), verdict("incorrect", ["partially_supported"]), "unsupported_claim"),
    (rec(), verdict("partial", ["supported"]), "misread_evidence"),
    (rec(), None, "unjudged"),
    (rec(), {"verdict": "correct", "error": {"message": "x"}}, "unjudged"),
    (rec(error={"type": "X"}), None, "run_error"),
]


@pytest.mark.parametrize("record, judgment, cause", CASES)
def test_root_cause_rules(record, judgment, cause):
    assert failures.classify(record, judgment)["cause"] == cause
    assert cause is None or cause in failures.CAUSES


def test_cli_writes_failures_next_to_the_run(run_dir, tmp_path, capsys):
    judge.main([str(run_dir), "--judge-config", str(tmp_path / "judge.yaml")], client=FakeJudge(verdict="partial"))
    counts = failures.main([str(run_dir)])
    rows = [json.loads(line) for line in (run_dir / "failures.jsonl").read_text().splitlines()]
    assert [r["cause"] for r in rows] == ["misread_evidence", None]
    assert counts == {"run": {"misread_evidence": 1}} and "misread_evidence" in capsys.readouterr().out


def test_evaluation_page_leaderboard_and_trace(run_dir, tmp_path, monkeypatch):
    judge.main([str(run_dir), "--judge-config", str(tmp_path / "judge.yaml")], client=FakeJudge())
    monkeypatch.setenv("BENCH_RESULTS_DIR", str(run_dir.parent))
    monkeypatch.chdir(REPO)
    at = AppTest.from_file(str(PAGE), default_timeout=60)
    at.run()
    assert not at.exception
    leaderboard = at.dataframe[0].value
    assert list(leaderboard["config"]) == ["tiny"] and leaderboard["accuracy"].iloc[0] == 1.0

    at.selectbox(key="eval_trace_question").set_value("G002").run()
    assert not at.exception
    assert any("Abstained" in c.value for c in at.caption)


def test_evaluation_page_without_runs(tmp_path, monkeypatch):
    monkeypatch.setenv("BENCH_RESULTS_DIR", str(tmp_path))
    monkeypatch.chdir(REPO)
    at = AppTest.from_file(str(PAGE), default_timeout=60)
    at.run()
    assert not at.exception and any("No benchmark runs" in i.value for i in at.info)
