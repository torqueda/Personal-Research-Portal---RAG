"""Config inheritance and sweep tests: `extends`, running and judging several configs, and resuming a sweep."""
import json

import pytest

from src.bench import judge, sweep
from src.bench import run as bench_run
from src.bench.config import ConfigError, load_config
from test_bench import FakeClient, HashEmbedder, corpus  # noqa: F401  (corpus is a fixture)
from test_judge import ITEMS, FakeJudge


def test_extends_layers_a_config_over_its_parent(corpus, tmp_path):
    child = tmp_path / "ablations" / "k2.yaml"
    child.parent.mkdir()
    child.write_text("extends: ../tiny.yaml\ndescription: fewer chunks\nretrieval: {k: 2}\nprompt: {skip_sections: []}\n", encoding="utf-8")
    cfg, base = load_config(child), load_config(corpus / "tiny.yaml")
    assert cfg["name"] == "k2" and cfg["description"] == "fewer chunks"
    assert cfg["retrieval"]["k"] == 2 and cfg["retrieval"]["candidate_k"] == base["retrieval"]["candidate_k"]
    assert cfg["chunking"] == base["chunking"] and cfg["prompt"]["skip_sections"] == [] and base["prompt"]["skip_sections"]

    loop = tmp_path / "loop.yaml"
    loop.write_text("extends: loop.yaml\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="loop"):
        load_config(loop)


def test_sweep_runs_judges_and_resumes(corpus, tmp_path, monkeypatch):
    gold = tmp_path / "gold.jsonl"
    gold.write_text("".join(json.dumps(i) + "\n" for i in ITEMS), encoding="utf-8")
    child = tmp_path / "k2.yaml"
    child.write_text("extends: tiny.yaml\nretrieval: {k: 2}\n", encoding="utf-8")
    (tmp_path / "judge.yaml").write_text("model: gemini-test\nprice_per_million_tokens: {input: 0.30, output: 2.50}\n", encoding="utf-8")
    monkeypatch.setattr(bench_run, "SentenceTransformerEmbedder", lambda *a, **k: HashEmbedder())
    monkeypatch.setattr(bench_run, "OllamaClient", FakeClient)
    judges = []
    monkeypatch.setattr(judge, "make_client", lambda cfg, cache_dir: judges.append(FakeJudge()) or judges[-1])
    common = ["--gold", str(gold), "--judge", "--judge-config", str(tmp_path / "judge.yaml"),
              "--results-dir", str(tmp_path / "results"), "--cache-dir", str(tmp_path / "cache")]

    assert sweep.main([str(corpus / "tiny.yaml"), str(child)] + common) == 0
    runs = sorted((tmp_path / "results").iterdir())
    assert len(runs) == 2 and len(judges) == 2 and all((r / "judgments.jsonl").exists() for r in runs)
    assert {json.loads((r / "summary.json").read_text())["config"] for r in runs} == {"tiny", "k2"}

    assert sweep.main([str(corpus / "tiny.yaml"), str(child)] + common) == 0
    assert len(list((tmp_path / "results").iterdir())) == 2 and len(judges) == 2

    assert sweep.main([str(tmp_path / "missing.yaml"), str(child)] + common) == 1
    assert len(judges) == 2
