"""Benchmark harness tests on a three-document corpus, with a hashed bag-of-words embedder and a fake generator."""
import csv
import json
import math
import re
import zlib

import numpy as np
import pytest

from src.bench import report as bench_report
from src.bench import run as bench_run
from src.bench.config import ConfigError, fingerprint, load_config
from src.bench.corpus import build_chunks, l2_normalize, load_or_build_index
from src.bench.generation import OllamaClient
from src.bench.mapping import EvidenceMapper, evidence_rank, join_adjacent
from src.bench.metrics import question_metrics
from src.bench.retrieval import Retriever
from src.bench.stats import bootstrap_ci, cohen_kappa, paired_comparison, scott_pi
from src.retrieve import tokenize

DOCS = {
    "S001": (
        "Abstract\n"
        "BIRD is a text-to-SQL benchmark with 95 databases spanning 37 professional domains. "
        "GPT-4 reaches 54.89% execution accuracy on BIRD, far below the human result of 92.96%.\n\n"
        "2 Method\n"
        "We collect questions from crowd workers and verify every SQL query twice for correctness before release.\n\n"
        "References\n"
        "[1] A reference list entry about zebras that should never be indexed or shown in any prompt."
    ),
    "S002": (
        "Abstract\n"
        "Lost in the middle: language models use information at the start or end of long contexts "
        "better than information placed in the middle.\n\n"
        "3 Results\n"
        "Accuracy follows a U-shaped curve as the position of the relevant document moves through the context window."
    ),
    "S003": (
        "Abstract\n"
        "Time series forecasting with dense encoders. TiDE matches transformer accuracy while training "
        "much faster on long-horizon forecasting benchmarks."
    ),
}
MANIFEST_FIELDS = ["source_id", "title", "authors", "year", "type", "venue", "link_or_doi", "relevance_note", "role", "corpus_version", "license", "added_on"]


class HashEmbedder:
    """Hashed bag-of-words vectors: deterministic, fast, and texts sharing words score higher."""

    def __init__(self, dim=256):
        self.dim = dim
        self.calls = 0

    def encode(self, texts):
        self.calls += 1
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, text in enumerate(texts):
            for tok in tokenize(text):
                out[i, zlib.crc32(tok.encode()) % self.dim] += 1.0
        return l2_normalize(out)


def ok_generation(answer, prompt_tokens=100):
    return {"status": "ok", "answer": answer, "error": None, "wall_ms": 5, "cache_hit": False,
            "usage": {"prompt_eval_count": prompt_tokens, "eval_count": 20, "done_reason": "stop"}}


class FakeClient:
    """Cites the first evidence chunk in the prompt; abstains when the question mentions Claude."""

    def __init__(self, *args, **kwargs):
        self.prompts = []

    def version(self):
        return "0.0-test"

    def model_digest(self):
        return "sha256-test"

    def generate(self, prompt, temperature):
        self.prompts.append(prompt)
        if "Claude" in prompt.split("Question:")[1].split("Evidence snippets")[0]:
            return ok_generation("Not found in the corpus.")
        first = re.search(r"\[(S\d{3}::c\d{5})\]", prompt.split("Evidence snippets")[1]).group(1)
        return ok_generation(f"The answer is in the evidence [{first}].")


@pytest.fixture
def corpus(tmp_path):
    processed = tmp_path / "processed"
    processed.mkdir()
    with (tmp_path / "Corpus.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS)
        w.writeheader()
        for sid, text in DOCS.items():
            w.writerow({"source_id": sid, "title": f"Paper {sid}", "authors": "A. Author", "year": "2024", "type": "Paper",
                        "venue": "arXiv", "link_or_doi": "arXiv:0000.00000", "role": "core", "corpus_version": "v2", "license": "CC-BY-4.0"})
            (processed / f"{sid}.txt").write_text(text, encoding="utf-8")
    config = tmp_path / "tiny.yaml"
    config.write_text(
        f"corpus: {{manifest: {tmp_path / 'Corpus.csv'}, processed_dir: {processed}}}\n"
        "chunking: {size_chars: 200, overlap_chars: 60, min_chars: 40}\n"
        "embedding: {revision: test}\n"
        "retrieval: {k: 3, candidate_k: 10}\n",
        encoding="utf-8",
    )
    return tmp_path


@pytest.fixture
def cfg(corpus):
    return load_config(corpus / "tiny.yaml")


@pytest.fixture
def bundle(cfg, tmp_path):
    return load_or_build_index(cfg, HashEmbedder, cache_dir=tmp_path / "cache", log=lambda _: None)


def gold_items():
    return [
        {"id": "G001", "type": "numeric", "difficulty": "easy", "split": "dev", "answerable": True, "author": "tester",
         "question": "What execution accuracy does GPT-4 reach on BIRD?",
         "evidence": [{"source_id": "S001", "page": 1, "quote": "GPT-4 reaches 54.89% execution accuracy on BIRD"}]},
        {"id": "G002", "type": "unanswerable", "difficulty": "hard", "split": "dev", "answerable": False, "author": "tester",
         "question": "What execution accuracy does Claude reach on BIRD?", "evidence": []},
        {"id": "G003", "type": "single_fact", "difficulty": "easy", "split": "test", "answerable": True, "author": "tester",
         "question": "How does accuracy change with the position of the relevant document?",
         "evidence": [{"source_id": "S002", "page": 1, "quote": "Accuracy follows a U-shaped curve"}]},
    ]


# --- config ---

def test_config_defaults_name_and_rejects_bad_settings(corpus, tmp_path):
    cfg = load_config(corpus / "tiny.yaml")
    assert cfg["name"] == "tiny" and cfg["retrieval"]["lexical_boost"] == 0.15
    for text, message in (("retrieval: {topk: 3}\nembedding: {revision: x}", "unknown config key: retrieval.topk"),
                          ("retrieval: {method: sparse}\nembedding: {revision: x}", "retrieval.method"),
                          ("chunking: {size_chars: 100}", "embedding.revision is required")):
        path = tmp_path / "bad.yaml"
        path.write_text(text, encoding="utf-8")
        with pytest.raises(ConfigError, match=re.escape(message)):
            load_config(path)


def test_fingerprint_is_stable_and_sensitive(cfg):
    same = json.loads(json.dumps(cfg))
    assert fingerprint(same) == fingerprint(cfg)
    same["retrieval"]["k"] = 4
    assert fingerprint(same) != fingerprint(cfg)
    assert fingerprint(same, ["corpus", "embedding"]) == fingerprint(cfg, ["corpus", "embedding"])


# --- chunking and index cache ---

def test_index_is_cached_per_corpus_and_chunking(cfg, tmp_path):
    embedders = []

    def get_embedder():
        embedders.append(HashEmbedder())
        return embedders[-1]

    first = load_or_build_index(cfg, get_embedder, cache_dir=tmp_path / "cache", log=lambda _: None)
    again = load_or_build_index(cfg, get_embedder, cache_dir=tmp_path / "cache", log=lambda _: None)
    assert len(embedders) == 1 and again.key == first.key
    assert np.array_equal(again.embeddings, first.embeddings) and again.chunks == first.chunks

    cfg["chunking"]["size_chars"] = 300
    assert load_or_build_index(cfg, get_embedder, cache_dir=tmp_path / "cache", log=lambda _: None).key != first.key
    cfg["chunking"]["size_chars"] = 200
    (tmp_path / "processed" / "S003.txt").write_text(DOCS["S003"] + " Edited.", encoding="utf-8")
    assert load_or_build_index(cfg, get_embedder, cache_dir=tmp_path / "cache", log=lambda _: None).key != first.key


def test_section_and_fixed_chunking_skip_references(cfg):
    for strategy in ("section", "fixed"):
        cfg["chunking"]["strategy"] = strategy
        chunks = build_chunks(cfg["corpus"], cfg["chunking"])
        assert [c["chunk_id"] for c in chunks] == [f"{c['source_id']}::c{i:05d}" for i, c in enumerate(chunks)]
        assert not any("zebras" in c["text"] for c in chunks)
        assert {c["source_id"] for c in chunks} == set(DOCS)
    assert all(c["section"] for c in chunks)


def test_corpus_version_must_match(cfg, tmp_path):
    cfg["corpus"]["version"] = "v3"
    with pytest.raises(ValueError, match="corpus v3"):
        load_or_build_index(cfg, HashEmbedder, cache_dir=tmp_path / "cache", log=lambda _: None)


# --- retrieval ---

@pytest.mark.parametrize("method", ["dense", "bm25", "hybrid"])
def test_retrieval_methods_find_the_right_document(cfg, bundle, method):
    cfg["retrieval"]["method"] = method
    embedder = HashEmbedder()
    results = Retriever(cfg["retrieval"], bundle, lambda: embedder).search("GPT-4 execution accuracy on BIRD")
    assert [r["rank"] for r in results] == list(range(1, len(results) + 1)) and len(results) <= cfg["retrieval"]["k"]
    assert results[0]["source_id"] == "S001"
    if method == "hybrid":
        assert set(results[0]["component_ranks"]) <= {"dense", "bm25"}


# --- gold quote mapping ---

def test_mapping_single_chunk_straddling_and_missing():
    chunks = [
        {"chunk_id": "S001::c00000", "source_id": "S001", "text": "alpha beta gamma. The quick brown fox jumps over"},
        {"chunk_id": "S001::c00001", "source_id": "S001", "text": "the lazy dog near the river bank. delta epsilon zeta eta"},
        {"chunk_id": "S002::c00002", "source_id": "S002", "text": "The quick brown fox jumps over the lazy dog near the river bank."},
    ]
    mapper = EvidenceMapper(chunks)
    quote = "The quick brown fox jumps over the lazy dog near the river bank."
    assert mapper.map("S002", quote) == [["S002::c00002"]]
    assert mapper.map("S001", quote) == [["S001::c00000", "S001::c00001"]]
    assert mapper.map("S001", "an unrelated sentence about zebras and giraffes") == []
    assert mapper.map("S009", quote) == []

    overlapping = EvidenceMapper([
        {"chunk_id": "S001::c00000", "source_id": "S001", "text": "alpha beta. The quick brown fox jumps over the"},
        {"chunk_id": "S001::c00001", "source_id": "S001", "text": "jumps over the lazy dog near the river bank. delta"},
    ])
    assert overlapping.map("S001", quote) == [["S001::c00000", "S001::c00001"]]


def test_join_adjacent_drops_repeated_overlap_only():
    assert join_adjacent("one two three four", "three four five six") == "one two three four five six"
    assert join_adjacent("ends with e", "each word") == "ends with e each word"


def test_evidence_rank_uses_the_best_fully_retrieved_set():
    sets = [["a"], ["b", "c"]]
    assert evidence_rank(sets, {"a": 5, "b": 2, "c": 4}) == 4
    assert evidence_rank(sets, {"b": 1}) is None
    assert evidence_rank([], {"a": 1}) is None


# --- running items ---

def test_run_item_records_retrieval_evidence_and_generation(cfg, bundle):
    embedder = HashEmbedder()
    retriever = Retriever(cfg["retrieval"], bundle, lambda: embedder)
    mapper = EvidenceMapper(bundle.chunks)
    answerable, unanswerable, _ = gold_items()

    rec = bench_run.run_item(answerable, cfg, retriever, mapper, FakeClient(), {})
    assert rec["error"] is None
    ev = rec["evidence"][0]
    assert ev["chunk_sets"] and ev["rank"] == 1 and ev["source_rank"] == 1 and ev["in_prompt"]
    gen = rec["generation"]
    assert not gen["abstained"] and gen["valid"] and not gen["retry_used"] and gen["prompt_tokens"] == 100
    m = question_metrics(rec)
    assert m["hit"] == 1.0 and m["mrr"] == 1.0 and m["false_abstention"] == 0.0 and m["cites_gold_evidence"] == 1.0

    rec = bench_run.run_item(unanswerable, cfg, retriever, mapper, FakeClient(), {})
    assert rec["generation"]["abstain_reason"] == "model"
    assert question_metrics(rec) == {"correct_abstention": 1.0, "retry_used": 0.0}


def test_trimmed_evidence_is_not_visible(cfg, bundle):
    cfg["prompt"]["max_evidence_chars"] = 20
    embedder = HashEmbedder()
    rec = bench_run.run_item(gold_items()[0], cfg, Retriever(cfg["retrieval"], bundle, lambda: embedder), EvidenceMapper(bundle.chunks), None, {})
    assert rec["evidence"][0]["rank"] is not None and not rec["evidence"][0]["in_prompt"]
    assert rec["generation"] is None


def test_generation_failure_is_an_error_not_an_abstention(cfg, bundle):
    class Down(FakeClient):
        def generate(self, prompt, temperature):
            return {"status": "error", "answer": "", "error": {"type": "ConnectionError", "message": "refused"}, "usage": {}, "wall_ms": None, "cache_hit": False}

    embedder = HashEmbedder()
    rec = bench_run.run_item(gold_items()[0], cfg, Retriever(cfg["retrieval"], bundle, lambda: embedder), EvidenceMapper(bundle.chunks), Down(), {})
    assert rec["error"]["type"] == "GenerationError"


def test_select_items_guards_the_test_split():
    items = gold_items()
    assert [i["id"] for i in bench_run.select_items(items, "dev", False, [], None)] == ["G001", "G002"]
    with pytest.raises(SystemExit, match="allow-test"):
        bench_run.select_items(items, "test", False, [], None)
    with pytest.raises(SystemExit, match="allow-test"):
        bench_run.select_items(items, "all", False, [], None)
    assert len(bench_run.select_items(items, "all", True, [], 2)) == 2
    unsplit = [{k: v for k, v in i.items() if k != "split"} for i in items]
    with pytest.raises(SystemExit, match="no split assignments"):
        bench_run.select_items(unsplit, "dev", False, [], None)
    with pytest.raises(SystemExit, match="unknown item IDs: G404"):
        bench_run.select_items(items, "dev", False, ["G404"], None)


def test_end_to_end_run_and_report(corpus, tmp_path, monkeypatch):
    gold = tmp_path / "gold.jsonl"
    gold.write_text("".join(json.dumps(i) + "\n" for i in gold_items()), encoding="utf-8")
    monkeypatch.setattr(bench_run, "SentenceTransformerEmbedder", lambda *a, **k: HashEmbedder())
    monkeypatch.setattr(bench_run, "OllamaClient", FakeClient)
    common = ["--config", str(corpus / "tiny.yaml"), "--gold", str(gold), "--results-dir", str(tmp_path / "results"), "--cache-dir", str(tmp_path / "cache")]

    full = bench_run.main(common + ["--run-id", "full"])
    records = [json.loads(line) for line in (full / "per_question.jsonl").read_text().splitlines()]
    summary = json.loads((full / "summary.json").read_text())
    assert [r["id"] for r in records] == ["G001", "G002"]
    assert summary["gold"]["verified"] and summary["counts"]["errors"] == 0 and summary["mode"] == "full"
    assert summary["metrics"]["hit"]["mean"] == 1.0 and summary["metrics"]["correct_abstention"]["mean"] == 1.0
    assert (full / "config.yaml").exists() and json.loads((full / "environment.json").read_text())["ollama"]["digest"] == "sha256-test"
    with pytest.raises(SystemExit, match="already exists"):
        bench_run.main(common + ["--run-id", "full"])

    retrieval = bench_run.main(common + ["--run-id", "retrieval", "--retrieval-only"])
    assert "false_abstention" not in json.loads((retrieval / "summary.json").read_text())["metrics"]

    text = bench_report.main([str(full), str(retrieval)])
    assert "R2 vs. R1 (paired on 2 shared questions)" in text and "| evidence_recall | 1 | +0.000 |" in text

    board = bench_report.main(["--leaderboard", str(full), str(retrieval)])
    assert board.startswith("## Leaderboard vs. tiny") and "| tiny |  | 2 | 1.00 |" in board and "1.00 (+0.00)" in board


# --- generation cache ---

class FakeResponse:
    def __init__(self, payload):
        self.payload = payload

    def raise_for_status(self):
        pass

    def json(self):
        return self.payload


def test_generation_cache_keys_on_prompt_and_options(tmp_path, monkeypatch):
    posts = []
    monkeypatch.setattr("src.bench.generation.requests.get",
                        lambda url, timeout: FakeResponse({"models": [{"name": "llama3.2:latest", "digest": "abc"}]}))

    def post(url, json, timeout):
        posts.append(json)
        return FakeResponse({"response": f"answer {len(posts)}", "prompt_eval_count": 12, "eval_count": 3, "done_reason": "stop"})

    monkeypatch.setattr("src.bench.generation.requests.post", post)
    client = OllamaClient("llama3.2", "http://localhost:11434", 4096, 512, 7, 30, cache_dir=tmp_path)
    first = client.generate("prompt", 0.2)
    assert first["cache_hit"] is False and first["usage"]["prompt_eval_count"] == 12
    assert posts[0]["options"] == {"num_ctx": 4096, "num_predict": 512, "temperature": 0.2, "seed": 7}
    again = client.generate("prompt", 0.2)
    assert again["cache_hit"] is True and again["answer"] == "answer 1" and len(posts) == 1
    assert client.generate("prompt", 0.0)["answer"] == "answer 2"

    def refuse(url, json, timeout):
        raise ConnectionError("refused")

    monkeypatch.setattr("src.bench.generation.requests.post", refuse)
    assert client.generate("other prompt", 0.2)["status"] == "error"
    monkeypatch.setattr("src.bench.generation.requests.post", post)
    assert client.generate("other prompt", 0.2)["status"] == "ok"


def test_missing_model_names_the_pull_command(tmp_path, monkeypatch):
    monkeypatch.setattr("src.bench.generation.requests.get", lambda url, timeout: FakeResponse({"models": []}))
    with pytest.raises(RuntimeError, match="ollama pull qwen2.5:7b-instruct"):
        OllamaClient("qwen2.5:7b-instruct", "http://x", 4096, 512, 7, 30, cache_dir=tmp_path).model_digest()


# --- statistics ---

def test_agreement_statistics_match_hand_computed_values():
    a, b = [1, 1, 0, 0], [1, 0, 0, 0]
    assert cohen_kappa(a, b) == pytest.approx(0.5)
    assert scott_pi(a, b) == pytest.approx(7 / 15)
    assert math.isnan(cohen_kappa([1, 1], [1, 1]))


def test_bootstrap_and_paired_comparison():
    assert bootstrap_ci([0.5] * 10) == (0.5, 0.5)
    lo, hi = bootstrap_ci([0, 1] * 20)
    assert lo < 0.5 < hi
    better = paired_comparison([0.0] * 20, [1.0] * 20)
    assert better["diff"] == 1.0 and better["p_value"] < 0.01
    noise = paired_comparison([0, 1] * 10, [1, 0] * 10)
    assert noise["diff"] == 0.0 and noise["p_value"] > 0.5
