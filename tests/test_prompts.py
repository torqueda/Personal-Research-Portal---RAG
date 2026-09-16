"""Prompt-variant tests: answer extraction, abstention detection, quote parsing, and the variants inside the harness."""
import pytest

from src.bench import prompts
from src.bench import run as bench_run
from src.bench.config import CHOICES
from src.bench.mapping import EvidenceMapper
from src.bench.metrics import question_metrics
from src.bench.retrieval import Retriever
from src.query import PROMPT_TEMPLATE, answer_with_citations, sha8
from test_bench import HashEmbedder, bundle, cfg, corpus, gold_items, ok_generation  # noqa: F401  (fixtures)

RESULTS = [{"rank": 1, "score": 0.5, "chunk_id": "S001::c00000", "source_id": "S001", "section": "Abstract", "title": "BIRD",
            "text": "GPT-4 reaches 54.89% execution accuracy on BIRD, far below the human result of 92.96%."}]


def scripted(*answers):
    replies = list(answers)
    prompts_seen = []

    def generate(prompt, temperature):
        prompts_seen.append(prompt)
        return ok_generation(replies.pop(0))

    return generate, prompts_seen


def test_variant_names_match_the_config_choices():
    assert set(prompts.VARIANTS) == CHOICES[("prompt", "variant")]
    course = prompts.VARIANTS["course"]
    assert course.template is PROMPT_TEMPLATE and course.extract_answer("x ") == "x "


def test_course_defaults_are_unchanged():
    generate, seen = scripted("GPT-4 reaches 54.89% [S001::c00000].")
    out = answer_with_citations("What does GPT-4 reach?", RESULTS, generate, {})
    assert out["prompt_id"] == f"query_v1_{sha8(PROMPT_TEMPLATE)}" and seen[0].startswith(PROMPT_TEMPLATE[:60])
    assert out["valid_citations"] == ["S001::c00000"] and out["raw_text"] == out["answer_text"]


@pytest.mark.parametrize("text, expected", [
    ("Quotes:\n[S001::c00000] \"a\"\nAnswer:\nGPT-4 reaches 54.89% [S001::c00000].", "GPT-4 reaches 54.89% [S001::c00000]."),
    ("Quotes: (none)\nAnswer: Not found in the corpus.", "Not found in the corpus."),
    ("**Quotes:**\n- [S001::c00000] \"a\"\n\n**Answer:** It is 54.89% [S001::c00000].", "It is 54.89% [S001::c00000]."),
    ("2) Answer (with inline citations): yes [S001::c00000]", "yes [S001::c00000]"),
    ("No headers at all [S001::c00000].", "No headers at all [S001::c00000]."),
])
def test_after_answer_header(text, expected):
    assert prompts.after_answer_header(text) == expected


@pytest.mark.parametrize("text, expected", [
    ("Not found in the corpus.", True),
    ("1) Not found in the corpus.\n2) Cited chunks: [S001::c00000]", True),
    ("**Answer:** Not found in the corpus", True),
    ("- \"Not found in the corpus.\"", True),
    ("1. Answer (with inline citations): Not found in the corpus.", True),
    ("The corpus does not report this [S001::c00000].", False),
    ("Not found in the corpus for Claude, but GPT-4 reaches 54.89% [S001::c00000].", False),
])
def test_mentions_abstention(text, expected):
    assert prompts.mentions_abstention(text) is expected


def test_quotes_are_parsed_only_before_the_answer():
    raw = ('Quotes:\n[S001::c00000] "GPT-4 reaches 54.89%"\n- [S002::c00001]: “U-shaped curve”\nnot a quote line\n'
           'Answer:\n[S003::c00002] "this is in the answer, not a quote"')
    assert prompts.quotes_in(raw) == [("S001::c00000", "GPT-4 reaches 54.89%"), ("S002::c00001", "U-shaped curve")]


def test_quote_variant_validates_citations_in_the_answer_only():
    variant = prompts.VARIANTS["quote_then_answer"]
    generate, seen = scripted('Quotes:\n[S001::c00000] "GPT-4 reaches 54.89%"\nAnswer:\nGPT-4 reaches 54.89% [S001::c00000].')
    out = answer_with_citations("What does GPT-4 reach?", RESULTS, generate, {}, **variant.contract())
    assert "Quotes:" in seen[0] and out["answer_text"] == "GPT-4 reaches 54.89% [S001::c00000]."
    assert out["valid_citations"] == ["S001::c00000"] and not out["retry_used"] and out["raw_text"].startswith("Quotes:")

    generate, seen = scripted('Quotes:\n[S001::c00000] "GPT-4 reaches 54.89%"\nAnswer:\nGPT-4 reaches 54.89%.', "Answer: Not found in the corpus.")
    out = answer_with_citations("What does GPT-4 reach?", RESULTS, generate, {}, **variant.contract())
    assert out["retry_used"] and seen[1].endswith(prompts.QUOTE_STRICT_SUFFIX) and out["answer"] == "Not found in the corpus."


def test_abstention_fix_closes_the_numbered_abstention_gap():
    numbered = "1) Not found in the corpus.\n2) Cited chunks: [S001::c00000] (BIRD — Abstract)"
    course = answer_with_citations("q", RESULTS, scripted(numbered)[0], {})
    fixed = answer_with_citations("q", RESULTS, scripted(numbered)[0], {}, **prompts.VARIANTS["abstention_fix"].contract())
    assert course["answer"] != "Not found in the corpus." and course["valid_citations"] == ["S001::c00000"]
    assert fixed["answer"] == "Not found in the corpus." and not fixed["retry_used"]


class QuotingClient:
    def generate(self, prompt, temperature):
        cid = prompt.split("Evidence snippets")[1].split("[", 1)[1].split("]", 1)[0]
        return ok_generation(f'Quotes:\n[{cid}] "GPT-4 reaches 54.89% execution accuracy"\n[{cid}] "a sentence that is not there"\n'
                             f"Answer:\nGPT-4 reaches 54.89% [{cid}].")


def test_harness_checks_quote_fidelity(cfg, bundle):
    cfg["prompt"]["variant"] = "quote_then_answer"
    embedder = HashEmbedder()
    retriever = Retriever(cfg["retrieval"], bundle, lambda: embedder)
    rec = bench_run.run_item(gold_items()[0], cfg, retriever, EvidenceMapper(bundle.chunks), QuotingClient(), {})
    gen = rec["generation"]
    assert rec["error"] is None and gen["quotes"] == {"total": 2, "verified": 1}
    assert gen["answer_text"].startswith("GPT-4 reaches") and gen["raw_text"].startswith("Quotes:")
    assert question_metrics(rec)["quote_fidelity"] == 0.5


def test_code_fingerprint_changes_with_code(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert bench_run.code_fingerprint() is None
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "a.py").write_text("x = 1\n")
    first = bench_run.code_fingerprint()
    (tmp_path / "src" / "a.py").write_text("x = 2\n")
    second = bench_run.code_fingerprint()
    assert first and second != first
    (tmp_path / "src" / "app").mkdir()
    (tmp_path / "src" / "app" / "Home.py").write_text("print('ui')\n")
    (tmp_path / "src" / "bench").mkdir()
    (tmp_path / "src" / "bench" / "judge.py").write_text("x = 3\n")
    assert bench_run.code_fingerprint() == second
