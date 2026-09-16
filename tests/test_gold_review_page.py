"""Headless tests for the portal's Gold Review page, using temporary drafts and gold files.

They read the local corpus (a real FinanceBench quote and PDF page), so they are skipped
until `make fetch ingest` has been run.
"""
import json
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

REPO = Path(__file__).resolve().parents[1]
PAGE = REPO / "src" / "app" / "pages" / "5_Gold_Review.py"
QUOTE = "Notably, GPT-4-Turbo used with a retrieval system incorrectly answered or refused to answer 81% of questions."

pytestmark = pytest.mark.skipif(
    not (REPO / "data" / "processed" / "S029.txt").exists(),
    reason="needs the local corpus (make fetch ingest)",
)


def draft(draft_id, quote=QUOTE):
    return {
        "id": draft_id, "type": "numeric", "difficulty": "easy",
        "question": f"({draft_id}) What share of FinanceBench questions did GPT-4-Turbo with retrieval get wrong or refuse?",
        "answerable": True, "gold_answer": "81% of questions.", "key_points": ["81%"],
        "evidence": [{"source_id": "S029", "page": 1, "quote": quote}],
        "author": "", "drafted_by": "claude", "created": "2026-09-15", "review": {"status": "pending"},
    }


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def start(tmp_path, monkeypatch, drafts):
    drafts_path, gold_path = tmp_path / "drafts.jsonl", tmp_path / "gold.jsonl"
    drafts_path.write_text("".join(json.dumps(d) + "\n" for d in drafts), encoding="utf-8")
    monkeypatch.setenv("GOLD_DRAFTS_PATH", str(drafts_path))
    monkeypatch.setenv("GOLD_PATH", str(gold_path))
    monkeypatch.chdir(REPO)
    at = AppTest.from_file(str(PAGE), default_timeout=120)
    at.run()
    assert not at.exception
    return at, drafts_path, gold_path


def test_accept_writes_a_gold_item_and_marks_the_draft(tmp_path, monkeypatch):
    at, drafts_path, gold_path = start(tmp_path, monkeypatch, [draft("D001"), draft("D002")])

    at.button(key="accept_D001").click().run()

    assert not at.exception
    (gold_item,) = read_jsonl(gold_path)
    assert gold_item["id"] == "G001"
    assert gold_item["author"] == "tomas" and gold_item["drafted_by"] == "claude"
    assert "review" not in gold_item
    review = {d["id"]: d["review"] for d in read_jsonl(drafts_path)}["D001"]
    assert review["status"] == "accepted" and review["gold_id"] == "G001"


def test_reject_needs_a_reason_and_writes_no_gold_item(tmp_path, monkeypatch):
    at, drafts_path, gold_path = start(tmp_path, monkeypatch, [draft("D001"), draft("D002")])
    at.selectbox(key="gold_review_draft").set_value("D002").run()

    assert at.button(key="reject_D002").disabled
    at.text_input(key="reason_D002").input("duplicate of D001").run()
    at.button(key="reject_D002").click().run()

    assert not at.exception
    review = {d["id"]: d["review"] for d in read_jsonl(drafts_path)}["D002"]
    assert review["status"] == "rejected" and review["reason"] == "duplicate of D001"
    assert not gold_path.exists()


def test_a_quote_that_is_not_in_the_source_blocks_accept(tmp_path, monkeypatch):
    bad = draft("D001", quote="GPT-4-Turbo answered nearly every FinanceBench question correctly without retrieval.")
    at, _, gold_path = start(tmp_path, monkeypatch, [bad])

    assert any("quote not found" in e.value for e in at.error)
    assert at.button(key="accept_D001").disabled
    assert not gold_path.exists()
