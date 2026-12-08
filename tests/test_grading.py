"""Hand-grading tests: sampling across runs and types, human-judge agreement, and the Answer Grading page."""
import json
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from src.bench import grading, judge
from src.bench.stats import cohen_kappa
from test_bench import corpus  # noqa: F401  (fixture)
from test_judge import FakeJudge, run_dir  # noqa: F401  (fixture)

REPO = Path(__file__).resolve().parents[1]
PAGE = REPO / "src" / "app" / "pages" / "6_Answer_Grading.py"


def fake_run(run_id, types):
    records = {f"G{n:03d}": {"id": f"G{n:03d}", "type": t} for n, t in enumerate(types, 1)}
    judgments = {qid: {"id": qid, "verdict": "correct", "claims": []} for qid in records}
    return {"run_id": run_id, "dir": Path("results") / run_id, "records": records, "judgments": judgments}


def test_sample_spreads_across_runs_and_types_without_repeats():
    runs = [fake_run("a", ["numeric"] * 6 + ["synthesis"] * 2), fake_run("b", ["numeric"] * 3 + ["unanswerable"] * 3)]
    runs[1]["judgments"]["G004"]["verdict"] = "abstained"
    first = grading.sample_for_grading(runs, 6, seed=1)
    keys = [(e["run_id"], e["id"]) for e in first]
    assert len(set(keys)) == 6 and sum(run_id == "a" for run_id, _ in keys) == 3
    assert {e["type"] for e in first if e["run_id"] == "a"} == {"numeric", "synthesis"}
    assert ("b", "G004") not in keys
    assert grading.sample_for_grading(runs, 6, seed=1) == first
    more = grading.sample_for_grading(runs, 100, seed=1, existing=first)
    assert more[:6] == first and len({(e["run_id"], e["id"]) for e in more}) == len(more) == 13


def grade(run_id, qid, verdict, answer_sha8="aaaa", **fields):
    return {"run_id": run_id, "run_dir": "x", "id": qid, "verdict": verdict, "answer_sha8": answer_sha8,
            "key_points": None, "premise_addressed": None, "claim_labels": None, "claims_sha8": None, **fields}


def test_agreement_statistics_and_skips():
    claims = [{"claim": "c1", "label": "supported"}, {"claim": "c2", "label": "not_supported"}]
    judgments = {
        "G001": {"verdict": "correct", "answer_sha8": "aaaa", "key_points": [True, False], "claims": claims},
        "G002": {"verdict": "incorrect", "answer_sha8": "aaaa", "key_points": [False], "claims": []},
        "G003": {"verdict": "incorrect", "answer_sha8": "aaaa", "key_points": None, "claims": []},
        "G004": {"verdict": "correct", "answer_sha8": "aaaa", "key_points": None, "claims": []},
        "G005": {"verdict": "partial", "answer_sha8": "bbbb", "key_points": None, "claims": []},
        "G006": {"verdict": "correct", "answer_sha8": "aaaa", "key_points": None, "claims": claims},
    }
    grades = [
        grade("r", "G001", "correct", key_points=[True, True], claim_labels=["supported", "supported"],
              claims_sha8=grading.claims_sha8(judgments["G001"])),
        grade("r", "G002", "partial", key_points=[False]),
        grade("r", "G003", "incorrect"),
        grade("r", "G004", "correct"),
        grade("r", "G005", "partial"),
        grade("r", "G006", "correct", claim_labels=["supported", "supported"], claims_sha8="stale"),
        grade("gone", "G001", "correct"),
    ]
    result = grading.agreement(grades, {"r": {"judgments": judgments}})
    verdict = result["verdict"]
    assert verdict["n"] == 5 and verdict["percent_agreement"] == 0.8
    human, machine = ["correct", "partial", "incorrect", "correct", "correct"], ["correct", "incorrect", "incorrect", "correct", "correct"]
    assert verdict["cohen_kappa"] == pytest.approx(cohen_kappa(human, machine))
    assert result["key_points"]["n"] == 3 and result["key_points"]["percent_agreement"] == pytest.approx(2 / 3)
    assert result["claim_labels"]["n"] == 2 and result["claim_labels"]["percent_agreement"] == 0.5
    assert result["skipped"] == {"answer_changed": 1, "claims_changed": 1, "no_judgment": 1}
    json.dumps(grading.json_safe(grading.agreement([grade("r", "G004", "correct")], {"r": {"judgments": judgments}})), allow_nan=False)


def start_page(tmp_path, monkeypatch, sample):
    sample_path, grades_path = tmp_path / "sample.jsonl", tmp_path / "grades.jsonl"
    grading.write_jsonl(sample_path, sample)
    monkeypatch.setenv("GRADING_SAMPLE_PATH", str(sample_path))
    monkeypatch.setenv("HAND_GRADES_PATH", str(grades_path))
    monkeypatch.chdir(REPO)
    at = AppTest.from_file(str(PAGE), default_timeout=60)
    at.run()
    assert not at.exception
    return at, grades_path


def test_grading_page_saves_a_blind_grade(run_dir, tmp_path, monkeypatch):
    judge.main([str(run_dir), "--judge-config", str(tmp_path / "judge.yaml")], client=FakeJudge())
    sample = grading.sample_for_grading([grading.load_run_for_grading(run_dir)], 5)
    assert [e["id"] for e in sample] == ["G001"]  # G002 abstained
    at, grades_path = start_page(tmp_path, monkeypatch, sample)

    k = "run::G001"
    shown = " ".join(el.value for el in [*at.markdown, *at.caption, *at.text])
    assert "Matches." not in shown and "54.89% execution accuracy" in shown
    assert at.button(key=f"save_{k}").disabled
    at.radio(key=f"verdict_{k}").set_value("partial")
    at.checkbox(key=f"kp_{k}_1").check()
    at.selectbox(key=f"claim_{k}_0").set_value("supported")
    at.selectbox(key=f"claim_{k}_1").set_value("uncited")
    at.run()
    at.button(key=f"save_{k}").click().run()

    assert not at.exception
    (saved,) = grading.read_jsonl(grades_path)
    assert saved["verdict"] == "partial" and saved["key_points"] == [True, False]
    assert saved["claim_labels"] == ["supported", "uncited"] and saved["grader"] == "tomas"
    result = grading.agreement([saved], {"run": grading.load_run_for_grading(run_dir)})
    assert result["verdict"]["percent_agreement"] == 0.0
    assert result["key_points"]["percent_agreement"] == 1.0 and result["claim_labels"]["percent_agreement"] == 1.0


def test_saving_over_an_ai_grade_keeps_its_provenance():
    ai = {"run_id": "r", "id": "G1", "grader": "codex-ai-review", "reviewer_type": "ai", "graded_on": "2026-09-16",
          "verdict": "correct", "key_points": [True], "premise_addressed": None, "claim_labels": ["supported"], "notes": "ai note"}
    same = {"run_id": "r", "id": "G1", "grader": "tomas", "graded_on": "2026-09-17", "verdict": "correct",
            "key_points": [True], "premise_addressed": None, "claim_labels": ["supported"], "notes": "ai note"}
    confirmed = grading.merge_grade(ai, same)
    assert confirmed["grader"] == "codex-ai-review" and confirmed["reviewer_type"] == "ai"
    assert confirmed["confirmed_by"] == "tomas" and confirmed["confirmed_on"] == "2026-09-17"

    revised = grading.merge_grade(ai, {**same, "verdict": "partial"})
    assert revised["verdict"] == "partial" and revised["grader"] == "tomas"
    assert revised["reviewer_type"] == "human" and revised["revised_from"] == "codex-ai-review"

    assert grading.merge_grade(None, same) == same
    assert grading.merge_grade({**ai, "reviewer_type": "human"}, same) == same


def test_grading_page_navigation_arrows(run_dir, tmp_path, monkeypatch):
    judge.main([str(run_dir), "--judge-config", str(tmp_path / "judge.yaml")], client=FakeJudge())
    run = grading.load_run_for_grading(run_dir)
    sample = [{"run_id": run["run_id"], "run_dir": str(run_dir), "id": qid, "type": run["records"][qid]["type"]}
              for qid in ("G001", "G002")]
    at, _ = start_page(tmp_path, monkeypatch, sample)
    assert at.button(key="grading_prev").disabled and not at.button(key="grading_next").disabled
    assert any("Answer 1 of 2" in c.value for c in at.caption)

    at.button(key="grading_next").click().run()
    assert not at.exception and at.session_state["grading_item"].endswith("G002")
    assert any("Answer 2 of 2" in c.value for c in at.caption)
    assert at.button(key="grading_next").disabled and not at.button(key="grading_prev").disabled

    at.button(key="grading_prev").click().run()
    assert at.session_state["grading_item"].endswith("G001")


def test_grading_page_without_a_sample(tmp_path, monkeypatch):
    at, _ = start_page(tmp_path, monkeypatch, [])
    assert any("No sampled answers" in el.value for el in at.info)


def test_blind_sample_leaves_out_seen_questions_and_never_repeats_a_question():
    runs = [fake_run("base_test", ["numeric"] * 5 + ["synthesis"] * 3), fake_run("v2_test", ["numeric"] * 5 + ["synthesis"] * 3)]
    seen = [{"run_id": "old", "id": "G001"}, {"run_id": "old", "id": "G006"}]
    rows = grading.blind_sample(runs, 50, seed=3, seen=seen)
    ids = [r["id"] for r in rows]
    assert len(ids) == len(set(ids)) == 6  # 8 questions, 2 seen; each question once, from either run
    assert not {"G001", "G006"} & set(ids)
    assert {r["run_id"] for r in rows} == {"base_test", "v2_test"}
    assert all(r["blind"] for r in rows) and sorted(r["blind_n"] for r in rows) == list(range(1, 7))
    assert grading.blind_sample(runs, 50, seed=3, seen=seen) == rows


def test_agreement_between_two_reviewers():
    mine = [grade("r", "G001", "correct"), grade("r", "G002", "incorrect"), grade("r", "G003", "partial"), grade("r", "G009", "correct")]
    theirs = [grade("r", "G001", "correct"), grade("r", "G002", "partial"), grade("r", "G003", "partial", answer_sha8="zzzz")]
    result = grading.agreement_between(mine, theirs)
    assert result["verdict"]["n"] == 2 and result["verdict"]["percent_agreement"] == 0.5
    assert result["skipped"] == {"not_in_other": 1, "answer_changed": 1}


def test_grading_page_hides_the_system_in_a_blind_sample(run_dir, tmp_path, monkeypatch):
    judge.main([str(run_dir), "--judge-config", str(tmp_path / "judge.yaml")], client=FakeJudge())
    rows = grading.blind_sample([grading.load_run_for_grading(run_dir)], 5)
    assert [r["id"] for r in rows] == ["G001"]
    at, _ = start_page(tmp_path, monkeypatch, rows)
    shown = " ".join(str(e.value) for e in [*at.caption, *at.markdown]) + " ".join(o for sb in at.selectbox for o in sb.options)
    assert "Answer 01" in shown and "run run" not in shown and "· run" not in shown
