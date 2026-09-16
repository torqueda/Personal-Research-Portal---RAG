"""Judge tests: prompt inputs, output validation, metrics from judgments, and a full judge pass over a tiny run with a fake judge."""
import json
import re

import pytest

from src.bench import judge
from src.bench import run as bench_run
from src.bench.metrics import question_metrics
from test_bench import DOCS, FakeClient, HashEmbedder, corpus  # noqa: F401  (corpus is a fixture)

ITEMS = [
    {"id": "G001", "type": "numeric", "difficulty": "easy", "split": "dev", "answerable": True, "author": "tester",
     "question": "What execution accuracy does GPT-4 reach on BIRD?",
     "gold_answer": "GPT-4 reaches 54.89% execution accuracy on BIRD, far below the human 92.96%.",
     "key_points": ["54.89% execution accuracy", "human result of 92.96%"],
     "evidence": [{"source_id": "S001", "page": 1, "quote": "GPT-4 reaches 54.89% execution accuracy on BIRD"}]},
    {"id": "G002", "type": "unanswerable", "difficulty": "hard", "split": "dev", "answerable": False, "author": "tester",
     "question": "What execution accuracy does Claude reach on BIRD?", "gold_answer": "The corpus doesn't report it.",
     "key_points": [], "evidence": []},
]


class FakeJudge:
    model = "gemini-test"

    def __init__(self, verdict="correct"):
        self.verdict = verdict
        self.prompts = []

    def complete(self, system, prompt, schema):
        self.prompts.append(prompt)
        usage = {"prompt_tokens": 1000, "output_tokens": 200, "thinking_tokens": 100}
        if schema is judge.GRADE_SCHEMA:
            data = {"rationale": "Matches.", "key_points": [{"number": 1, "covered": True}, {"number": 2, "covered": False}],
                    "premise_addressed": False, "verdict": self.verdict}
        else:
            cited = re.findall(r"\[(S\d{3}::c\d{5})\]", prompt.split("System answer:")[1].split(">>>")[0])
            data = {"claims": [{"claim": "GPT-4 reaches 54.89%.", "citations": cited[:1], "label": "supported"},
                               {"claim": "Humans reach 92.96%.", "citations": [], "label": "supported"}]}
        return {"status": "ok", "data": data, "usage": usage, "model_version": "gemini-test-001", "finish_reason": "STOP",
                "wall_ms": 3, "cache_hit": False, "error": None}


@pytest.fixture
def run_dir(corpus, tmp_path, monkeypatch):
    gold = tmp_path / "gold.jsonl"
    gold.write_text("".join(json.dumps(i) + "\n" for i in ITEMS), encoding="utf-8")
    monkeypatch.setattr(bench_run, "SentenceTransformerEmbedder", lambda *a, **k: HashEmbedder())
    monkeypatch.setattr(bench_run, "OllamaClient", FakeClient)
    out = bench_run.main(["--config", str(corpus / "tiny.yaml"), "--gold", str(gold), "--results-dir", str(tmp_path / "results"),
                          "--cache-dir", str(tmp_path / "cache"), "--run-id", "run"])
    (tmp_path / "judge.yaml").write_text("model: gemini-test\nprice_per_million_tokens: {input: 0.30, output: 2.50}\n", encoding="utf-8")
    return out


def test_judge_run_writes_judgments_and_metrics(run_dir, tmp_path):
    fake = FakeJudge()
    summary = judge.main([str(run_dir), "--judge-config", str(tmp_path / "judge.yaml")], client=fake)
    judgments = [json.loads(line) for line in (run_dir / "judgments.jsonl").read_text().splitlines()]
    assert [j["verdict"] for j in judgments] == ["correct", "abstained"]
    first = judgments[0]
    assert first["key_points"] == [True, False] and first["premise_addressed"] is None
    assert [c["label"] for c in first["claims"]] == ["supported", "uncited"] and first["claims"][1]["judge_label"] == "supported"
    assert len(fake.prompts) == 2 and "Cited chunks" not in fake.prompts[0]
    assert "54.89% execution accuracy" in fake.prompts[0] and "S001::c" in fake.prompts[1]

    m = summary["metrics"]
    assert m["accuracy"]["mean"] == 1.0 and m["key_point_coverage"]["mean"] == 0.5
    assert m["supported_claims"]["mean"] == 0.5 and m["uncited_claims"]["mean"] == 0.5
    assert m["unanswerable_handled"]["mean"] == 1.0 and m["evidence_recall"]["mean"] == 1.0
    meta = summary["judge"]
    assert meta["model"] == "gemini-test" and meta["model_versions"] == ["gemini-test-001"] and not meta["partial"]
    assert meta["spent_usd"] == pytest.approx(2 * (1000 * 0.30 + 300 * 2.50) / 1e6)
    assert meta["label_adjustments"] == 1
    assert json.loads((run_dir / "summary.json").read_text())["judge"]["calls"] == 2


def test_judge_stops_at_budget_and_guards_inputs(run_dir, tmp_path):
    config = str(tmp_path / "judge.yaml")
    with pytest.raises(SystemExit, match=r"budget"):
        judge.main([str(run_dir), "--judge-config", config, "--max-usd", "0.000001"], client=FakeJudge())
    assert not (run_dir / "judgments.jsonl").exists()

    same_family = tmp_path / "llama_judge.yaml"
    same_family.write_text("model: llama3.1:8b\nprice_per_million_tokens: {input: 0, output: 0}\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="different from the generator"):
        judge.main([str(run_dir), "--judge-config", str(same_family)], client=FakeJudge())

    gold = tmp_path / "gold.jsonl"
    gold.write_text(gold.read_text() + "\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="changed since this run"):
        judge.main([str(run_dir), "--judge-config", config], client=FakeJudge())

    judge.main([str(run_dir), "--judge-config", config, "--gold", str(gold)], client=FakeJudge())
    (tmp_path / "processed" / "S003.txt").write_text(DOCS["S003"] + " Edited.", encoding="utf-8")
    with pytest.raises(SystemExit, match="corpus changed"):
        judge.main([str(run_dir), "--judge-config", config, "--gold", str(gold)], client=FakeJudge())


def test_strip_cited_list_variants():
    body = "1. GPT-4 reaches 54.89% [S001::c00000]."
    for tail in ("\n\n2. Cited chunks:\n- S001::c00000: Abstract", '\n2) "Cited chunks" list:\n* [S001::c00000]',
                 "\n\n**Cited chunks**\n- S001::c00000", "\nCited chunks: S001::c00000"):
        assert judge.strip_cited_list(body + tail) == body
    assert judge.strip_cited_list(body) == body
    assert judge.strip_cited_list("Cited chunks: [S001::c00000]") == "Cited chunks: [S001::c00000]"


def test_check_grade_and_claims_validation():
    good = {"rationale": "ok", "key_points": [{"number": 2, "covered": True}, {"number": 1, "covered": False}], "premise_addressed": True, "verdict": "partial"}
    assert judge.check_grade(good, 2) == ("partial", [False, True], True, "ok")
    with pytest.raises(judge.JudgeError, match="key points \\[2\\]"):
        judge.check_grade({**good, "key_points": [{"number": 1, "covered": True}]}, 2)
    with pytest.raises(judge.JudgeError, match="unknown verdict"):
        judge.check_grade({**good, "verdict": "mostly"}, 2)
    with pytest.raises(judge.JudgeError, match="malformed"):
        judge.check_grade({"verdict": "correct"}, 0)

    claims = judge.check_claims({"claims": [
        {"claim": "a", "citations": ["[S001::c00000]"], "label": "supported"},
        {"claim": "b", "citations": ["S009::c00009"], "label": "supported"},
        {"claim": "c", "citations": ["S001::c00000"], "label": "uncited"},
    ]}, {"S001::c00000"})
    assert [(c["citations"], c["label"], c["judge_label"]) for c in claims] == [
        (["S001::c00000"], "supported", None), ([], "uncited", "supported"), (["S001::c00000"], "not_supported", "uncited")]


def test_judge_metrics_per_question_type():
    answered = {"answerable": True, "type": "false_premise", "generation": {"abstained": False, "retry_used": False, "cited": ["x"], "valid": ["x"]}}
    j = {"verdict": "partial", "key_points": [True, False, False, True], "premise_addressed": True,
         "claims": [{"label": "supported"}, {"label": "not_supported"}, {"label": "partially_supported"}, {"label": "uncited"}]}
    m = question_metrics(answered, j)
    assert (m["accuracy"], m["accuracy_lenient"], m["selective_accuracy"], m["key_point_coverage"], m["premise_addressed"]) == (0.0, 1.0, 0.0, 0.5, 1.0)
    assert (m["supported_claims"], m["unsupported_claims"], m["uncited_claims"]) == (0.25, 0.25, 0.25)

    abstained = {**answered, "type": "single_fact", "generation": {**answered["generation"], "abstained": True, "cited": []}}
    m = question_metrics(abstained, {"verdict": "abstained", "claims": []})
    assert m["accuracy"] == 0.0 and "selective_accuracy" not in m and "supported_claims" not in m

    refused = {"answerable": False, "type": "unanswerable", "generation": answered["generation"]}
    assert question_metrics(refused, {"verdict": "correct", "claims": []})["unanswerable_handled"] == 1.0
    assert question_metrics(refused, {"verdict": "incorrect", "claims": []})["unanswerable_handled"] == 0.0
    assert "accuracy" not in question_metrics(answered, {"verdict": "correct", "error": {"message": "x"}})


def test_model_family_and_config_validation(tmp_path):
    assert judge.model_family("llama3.2:latest") == judge.model_family("llama3.1:8b") == "meta"
    assert judge.model_family("qwen2.5:7b-instruct") == "qwen" and judge.model_family("gemini-3.5-flash-lite") == "google"
    assert judge.model_family("gpt-oss:20b") == "openai" and judge.model_family("mystery-model") is None
    bad = tmp_path / "bad.yaml"
    bad.write_text("model: gemini-x\nthinking_level: extreme\n", encoding="utf-8")
    with pytest.raises(judge.ConfigError, match="thinking_level.*price_per_million_tokens"):
        judge.load_judge_config(bad)
