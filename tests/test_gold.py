"""Tests for src/gold.py: quote normalization and matching, PDF page lookup, and per-item checks."""
import csv

import fitz
import pytest

from src.gold import Corpus, best_match, check_item, find_page, normalize

PAGES = [
    "Retrieval-augmented generation grounds answers in retrieved documents, but it still fails on global questions.",
    "Evaluation of RAG systems uses faithfulness, answer relevance, and context relevance as three separate aspects.",
    "Chunk size and overlap change what the retriever can find and what the generator sees.",
    "Appendix A lists the prompts used in every experiment.",
    "Appendix B reports additional results for smaller models.",
]
QUOTE = PAGES[1]


@pytest.fixture
def corpus(tmp_path):
    manifest = tmp_path / "Corpus.csv"
    with manifest.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["source_id", "title"])
        w.writeheader()
        w.writerow({"source_id": "S900", "title": "Test paper"})
    processed = tmp_path / "processed"
    processed.mkdir()
    (processed / "S900.txt").write_text("\n".join(PAGES), encoding="utf-8")
    pdf = tmp_path / "S900.pdf"
    doc = fitz.open()
    for text in PAGES:
        doc.new_page().insert_textbox(fitz.Rect(40, 40, 560, 800), text, fontsize=10)
    doc.save(pdf)
    doc.close()
    lock = tmp_path / "lock.csv"
    with lock.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["source_id", "file"])
        w.writeheader()
        w.writerow({"source_id": "S900", "file": str(pdf)})
    return Corpus(manifest, processed, lock)


def item(**overrides):
    base = {
        "id": "G001", "type": "single_fact", "difficulty": "easy", "split": "dev",
        "question": "Which aspects does the evaluation use?", "answerable": True,
        "gold_answer": "Faithfulness, answer relevance, and context relevance.",
        "key_points": ["faithfulness", "answer relevance", "context relevance"],
        "evidence": [{"source_id": "S900", "page": 2, "quote": QUOTE}],
        "author": "tester", "created": "2026-09-15",
    }
    base.update(overrides)
    return base


def test_normalize_unifies_typography_ligatures_and_hyphenation():
    assert normalize("“Quoted” text – with a hy-\nphen,  a ﬁ ligature") == '"Quoted" text - with a hyphen, a fi ligature'


def test_best_match_exact_near_and_unrelated():
    text = normalize(" ".join(PAGES))
    assert best_match(normalize(QUOTE), text) == 1.0
    assert best_match(normalize(QUOTE.replace("faithfulness", "faithfulnes")), text) >= 0.9
    assert best_match("Quarterly churn fell by forty-two percent after the rollout.", text) < 0.6


def test_find_page_returns_the_page_holding_the_quote(corpus):
    page, ratio = find_page(corpus.pages("S900"), normalize(QUOTE), 0.9)
    assert (page, ratio) == (2, 1.0)


def test_valid_item_has_no_errors(corpus):
    assert check_item(item(), corpus, 0.9, check_pages=True)[0] == []


def test_neighbouring_page_is_tolerated(corpus):
    assert check_item(item(evidence=[{"source_id": "S900", "page": 3, "quote": QUOTE}]), corpus, 0.9, check_pages=True)[0] == []


@pytest.mark.parametrize("overrides, expected", [
    ({"evidence": [{"source_id": "S900", "page": 5, "quote": QUOTE}]}, "on or next to page 5"),
    ({"evidence": [{"source_id": "S900", "page": 2, "quote": "The evaluation mostly checks whether answers sound confident."}]}, "quote not found"),
    ({"evidence": [{"source_id": "S999", "page": 2, "quote": QUOTE}]}, "unknown source_id"),
    ({"type": "synthesis"}, "at least two sources"),
    ({"type": "unanswerable", "answerable": False}, "must not list evidence"),
    ({"type": "unanswerable", "answerable": False, "evidence": [], "key_points": []}, "absence_check"),
    ({"type": "mechanism", "answerable": False}, "answerable=true"),
    ({"key_points": []}, "key_points"),
    ({"author": " "}, "empty author"),
    ({"id": "Q1"}, "id must look like G001"),
    ({"split": "train"}, "not dev or test"),
])
def test_rule_violations_are_reported(corpus, overrides, expected):
    errors, _ = check_item(item(**overrides), corpus, 0.9, check_pages=True)
    assert any(expected in e for e in errors), errors


def test_drafts_allow_draft_ids_empty_author_and_missing_page(corpus):
    draft = item(id="D001", author="", evidence=[{"source_id": "S900", "page": None, "quote": QUOTE}])
    errors, warnings = check_item(draft, corpus, 0.9, check_pages=True, drafts=True)
    assert errors == []
    assert any("no page yet" in w for w in warnings)
