"""The portal's serving layer: the pipeline wrapper, the Gemini generator, usage logging and the Status page.

No models, index or network: the retriever and generator are stand-ins.
"""
import json
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from src.app import pipeline as pl
from src.bench.config import load_config
from src.bench.prompts import VARIANTS

REPO = Path(__file__).resolve().parents[1]
CHUNK = {"rank": 1, "score": 0.9, "chunk_id": "S001::c00000", "source_id": "S001", "section": "Abstract",
         "title": "OptiGuide", "text": "OptiGuide answers what-if questions about supply chain optimization."}


class FakeRetriever:
    def search(self, question):
        return [dict(CHUNK)]


class FakeClient:
    def __init__(self, answers):
        self.answers = list(answers)
        self.prompts = []

    def generate(self, prompt, temperature):
        self.prompts.append(prompt)
        return {"status": "ok", "answer": self.answers.pop(0), "error": None, "usage": {"prompt_eval_count": 100, "eval_count": 20},
                "wall_ms": 50, "cache_hit": False}


def fake_pipeline(answers, mode="local"):
    p = object.__new__(pl.Pipeline)
    p.cfg = load_config(REPO / "configs" / "v2.yaml")
    p.mode, p.provider, p.model = mode, "fake", "fake-model"
    p.client = FakeClient(answers)
    p.retriever = FakeRetriever()
    p.manifest_map = {"S001": {"title": "OptiGuide", "year": "2023", "link_or_doi": "arXiv:2307.03875v2"}}
    p.variant = VARIANTS[p.cfg["prompt"]["variant"]]
    return p


@pytest.fixture
def usage(tmp_path, monkeypatch):
    monkeypatch.setenv("PORTAL_USAGE_DIR", str(tmp_path / "usage"))
    return tmp_path / "usage"


def test_cited_answer_is_logged(usage, tmp_path):
    out = fake_pipeline(["OptiGuide answers what-if questions [S001::c00000]."]).ask("What is OptiGuide?", thread_id="t1", log_dir=tmp_path)
    assert out["valid_citations"] == ["S001::c00000"] and "References" in out["answer"]
    rec = pl.read_usage()[0]
    assert rec["question"] == "What is OptiGuide?" and rec["abstained"] is False and rec["cited"] == 1
    assert rec["citation_check_failed_first"] is False and rec["citation_check_blocked"] is False
    thread = json.loads((tmp_path / "query.jsonl").read_text())
    assert thread["thread_id"] == "t1" and thread["generation"]["citation_validation"]["valid_citations"] == ["S001::c00000"]


def test_invalid_citation_is_blocked_after_retry(usage):
    out = fake_pipeline(["Made up [S999::c00001].", "Still made up [S999::c00001]."]).ask("What is OptiGuide?", log_dir=None)
    assert out["answer"] == "Not found in the corpus."
    rec = pl.read_usage()[0]
    assert rec["retry_used"] and rec["citation_check_failed_first"] and rec["citation_check_blocked"]
    assert rec["abstain_reason"] == "invalid_citations"


def test_retry_repairs_first_draft(usage):
    fake_pipeline(["No citations here.", "Fixed [S001::c00000]."]).ask("What is OptiGuide?", log_dir=None)
    rec = pl.read_usage()[0]
    assert rec["citation_check_failed_first"] and not rec["citation_check_blocked"] and not rec["abstained"]


def test_hosted_mode_logs_no_question_text_and_stops_at_daily_limit(usage, monkeypatch):
    monkeypatch.setenv("PORTAL_DAILY_LIMIT", "1")
    p = fake_pipeline(["A [S001::c00000].", "B [S001::c00000]."], mode="hosted")
    p.ask("private question", log_dir=None)
    assert "question" not in pl.read_usage()[0]
    with pytest.raises(pl.DailyLimitReached):
        p.ask("second question", log_dir=None)


def test_summary_excludes_cache_hits_from_latency():
    rows = [{"ts": "2026-12-07T10:00:00", "total_ms": 1000, "cache_hit": False, "abstained": False},
            {"ts": "2026-12-07T11:00:00", "total_ms": 3000, "cache_hit": False, "abstained": True},
            {"ts": "2026-12-08T10:00:00", "total_ms": 5, "cache_hit": True, "abstained": False}]
    s = pl.summarize_usage(rows)
    assert s["queries"] == 3 and s["days"] == 2 and s["timed"] == 2
    assert s["latency_p50_s"] in (1.0, 3.0) and s["abstention_rate"] == pytest.approx(1 / 3)


def test_gemini_generator_maps_the_response_and_caches(monkeypatch, tmp_path):
    from src.bench import generation

    class Resp:
        status_code = 200

        def json(self):
            return {"candidates": [{"content": {"parts": [{"text": "thinking", "thought": True}, {"text": "hi [S001::c00000]"}]},
                                    "finishReason": "MAX_TOKENS"}],
                    "usageMetadata": {"promptTokenCount": 7, "candidatesTokenCount": 3, "thoughtsTokenCount": 2}, "modelVersion": "v1"}

    calls = []
    monkeypatch.setattr(generation.requests, "post", lambda url, json, timeout, headers: calls.append(json) or Resp())
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    gen = generation.GeminiGenerator("gemini-3.1-flash-lite", 512, 7, 30, cache_dir=tmp_path)
    out = gen.generate("prompt", 0.2)
    assert out["status"] == "ok" and out["answer"] == "hi [S001::c00000]" and not out["cache_hit"]
    assert out["usage"]["eval_count"] == 3 and out["usage"]["done_reason"] == "length"
    assert calls[0]["generationConfig"]["maxOutputTokens"] == 512 and calls[0]["generationConfig"]["temperature"] == 0.2
    assert gen.generate("prompt", 0.2)["cache_hit"] and len(calls) == 1
    monkeypatch.delenv("GEMINI_API_KEY")
    assert gen.generate("other prompt", 0.2)["status"] == "error"


def test_gemini_config_differs_from_the_judge():
    import yaml

    judge = yaml.safe_load((REPO / "configs" / "judge.yaml").read_text())["model"]
    for name in ("v2_gemini", "demo_open"):
        cfg = load_config(REPO / "configs" / f"{name}.yaml")
        assert cfg["generation"]["provider"] == "gemini" and cfg["generation"]["model"] != judge


def test_open_subset_is_the_openly_licensed_papers():
    import csv

    rows = list(csv.DictReader((REPO / "data" / "manifest" / "Corpus.csv").open(encoding="utf-8")))
    import importlib.util

    spec = importlib.util.spec_from_file_location("open_subset", REPO / "scripts" / "open_subset.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _, subset = mod.open_rows(REPO / "data" / "manifest" / "Corpus.csv")
    assert len(subset) == 27 and {r["license"] for r in subset} == {"CC-BY-4.0", "CC0-1.0"}
    assert len(rows) == 64
    assert load_config(REPO / "configs" / "demo_open.yaml")["retrieval"] == load_config(REPO / "configs" / "v2.yaml")["retrieval"]


def test_status_page_renders(usage):
    pl.log_usage({"ts": "2026-12-07T10:00:00+00:00", "mode": "local", "config": "v2", "total_ms": 2000, "retrieval_ms": 100,
                  "generation_ms": 1900, "cache_hit": False, "abstained": False, "citation_check_blocked": False,
                  "citation_check_failed_first": False, "error": None})
    at = AppTest.from_file(str(REPO / "src" / "app" / "pages" / "7_Status.py")).run()
    assert not at.exception
    assert [m.value for m in at.metric][0] == "1"


@pytest.mark.parametrize("page", ["2_Threads", "3_Evaluation", "4_Artifacts", "5_Gold_Review", "6_Answer_Grading"])
def test_local_only_pages_stop_in_hosted_mode(page, monkeypatch):
    monkeypatch.setenv("PORTAL_MODE", "hosted")
    monkeypatch.chdir(REPO)
    at = AppTest.from_file(str(REPO / "src" / "app" / "pages" / f"{page}.py"), default_timeout=60).run()
    assert not at.exception
    assert [i.value for i in at.info] == ["This page is only available when the portal runs locally (make demo)."]
