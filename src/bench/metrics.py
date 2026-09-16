"""Metrics from per-question records: retrieval, evidence visibility, abstention, citations, efficiency, and (with judgments) answer quality."""
from __future__ import annotations

from collections import Counter
from typing import Any, Dict, List, Optional, Sequence

from src.bench.stats import estimate, percentile

# Order used in summaries and reports. Each is a per-question value in [0, 1]; absent where it doesn't apply.
METRICS = (
    "evidence_recall",     # share of gold quotes fully inside the top-k chunks
    "hit",                 # at least one gold quote retrieved
    "all_evidence",        # every gold quote retrieved (multi-source questions)
    "mrr",                 # 1 / rank at which the first gold quote is fully retrieved
    "source_recall",       # share of gold quotes whose document appears in the top k (right document, maybe wrong chunk)
    "evidence_indexed",    # share of gold quotes that some chunk contains at all (the chunker didn't drop them)
    "evidence_visible",    # share of gold quotes that survive the section filter and trimming into the prompt
    "correct_abstention",  # unanswerable questions answered "Not found in the corpus."
    "false_abstention",    # answerable questions answered "Not found in the corpus."
    "cites_gold_evidence", # non-abstaining answers that cite a chunk containing gold evidence
    "citation_validity",   # cited chunk IDs that were in the prompt
    "quote_fidelity",      # quote-then-answer: share of quotes actually in the cited evidence
    "retry_used",          # strict retry needed
)

# Need judgments (src/bench/judge.py).
JUDGE_METRICS = (
    "accuracy",             # answerable: judged correct; abstentions count as wrong
    "accuracy_lenient",     # answerable: judged correct or partial
    "selective_accuracy",   # answerable and answered: judged correct
    "key_point_coverage",   # answerable and answered: share of gold key points covered
    "premise_addressed",    # false-premise questions answered: the answer rejected or corrected the premise
    "unanswerable_handled", # unanswerable: abstained, or answered that the corpus lacks it
    "supported_claims",     # answered: share of claims their citations support
    "unsupported_claims",   # answered: share of cited claims their citations don't support
    "uncited_claims",       # answered: share of claims with no citation
)

ALL_METRICS = METRICS + JUDGE_METRICS


def _share(flags: Sequence[bool]) -> float:
    return sum(bool(f) for f in flags) / len(flags)


def _judge_metrics(rec: Dict[str, Any], judgment: Dict[str, Any], m: Dict[str, float]) -> None:
    verdict = judgment["verdict"]
    answered = verdict != "abstained"
    if rec.get("answerable"):
        m["accuracy"] = float(verdict == "correct")
        m["accuracy_lenient"] = float(verdict in ("correct", "partial"))
        if answered:
            m["selective_accuracy"] = float(verdict == "correct")
            if judgment.get("key_points"):
                m["key_point_coverage"] = _share(judgment["key_points"])
            if rec.get("type") == "false_premise" and judgment.get("premise_addressed") is not None:
                m["premise_addressed"] = float(judgment["premise_addressed"])
    else:
        m["unanswerable_handled"] = float(verdict in ("abstained", "correct"))
    labels = [c["label"] for c in judgment.get("claims") or []]
    if answered and labels:
        m["supported_claims"] = labels.count("supported") / len(labels)
        m["unsupported_claims"] = labels.count("not_supported") / len(labels)
        m["uncited_claims"] = labels.count("uncited") / len(labels)


def question_metrics(rec: Dict[str, Any], judgment: Optional[Dict[str, Any]] = None) -> Dict[str, float]:
    m: Dict[str, float] = {}
    evidence = rec.get("evidence") or []
    if rec.get("answerable") and evidence:
        ranks = [e["rank"] for e in evidence]
        found = [r for r in ranks if r is not None]
        m["evidence_recall"] = _share([r is not None for r in ranks])
        m["hit"] = float(bool(found))
        m["all_evidence"] = float(len(found) == len(ranks))
        m["mrr"] = 1.0 / min(found) if found else 0.0
        m["source_recall"] = _share([e["source_rank"] is not None for e in evidence])
        m["evidence_indexed"] = _share([bool(e["chunk_sets"]) for e in evidence])
        m["evidence_visible"] = _share([e["in_prompt"] for e in evidence])
    gen = rec.get("generation")
    if gen:
        m["false_abstention" if rec.get("answerable") else "correct_abstention"] = float(gen["abstained"])
        m["retry_used"] = float(gen["retry_used"])
        if gen["cited"]:
            m["citation_validity"] = len(gen["valid"]) / len(gen["cited"])
        quotes = gen.get("quotes")
        if quotes and quotes["total"] and not gen["abstained"]:
            m["quote_fidelity"] = quotes["verified"] / quotes["total"]
        if rec.get("answerable") and evidence and not gen["abstained"]:
            gold_chunks = {c for e in evidence for s in e["chunk_sets"] for c in s}
            m["cites_gold_evidence"] = float(bool(set(gen["valid"]) & gold_chunks))
        if judgment and not judgment.get("error"):
            _judge_metrics(rec, judgment, m)
    return m


def _estimates(per_question: List[Dict[str, float]]) -> Dict[str, Dict[str, Optional[float]]]:
    out = {}
    for name in ALL_METRICS:
        values = [q[name] for q in per_question if name in q]
        if values:
            out[name] = estimate(values)
    return out


def _distribution(values: List[float]) -> Dict[str, Optional[float]]:
    return {"p50": percentile(values, 50), "p95": percentile(values, 95), "max": max(values) if values else None, "n": len(values)}


def efficiency(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    gens = [r["generation"] for r in records if r.get("generation")]
    attempts = [a for g in gens for a in g["attempts"]]
    return {
        "retrieval_ms": _distribution([r["retrieval"]["ms"] for r in records if r.get("retrieval")]),
        "generation_ms": _distribution([g["latency_ms"] for g in gens if g["latency_ms"] is not None]),
        "prompt_tokens": _distribution([g["prompt_tokens"] for g in gens if g["prompt_tokens"] is not None]),
        "answer_tokens": _distribution([g["answer_tokens"] for g in gens if g["answer_tokens"] is not None]),
        "answers_truncated": sum(g["answer_truncated"] for g in gens),
        "prompts_over_budget": sum(g["prompt_over_budget"] for g in gens),
        "generation_calls": len(attempts),
        "generation_cache_hits": sum(bool(a["cache_hit"]) for a in attempts),
    }


def summarize(records: List[Dict[str, Any]], judgments: Optional[Dict[str, Dict[str, Any]]] = None) -> Dict[str, Any]:
    judgments = judgments or {}
    ok = [r for r in records if not r.get("error")]
    per_question = [question_metrics(r, judgments.get(r["id"])) for r in ok]
    types = sorted({r["type"] for r in ok})
    counts: Dict[str, Any] = {
        "questions": len(records),
        "errors": len(records) - len(ok),
        "by_type": dict(sorted(Counter(r["type"] for r in records).items())),
        "abstain_reasons": dict(Counter(r["generation"]["abstain_reason"] for r in ok if r.get("generation") and r["generation"]["abstained"])),
    }
    if judgments:
        judged = [judgments[r["id"]] for r in ok if r["id"] in judgments]
        counts["verdicts"] = dict(Counter(j["verdict"] for j in judged if not j.get("error")))
        counts["claim_labels"] = dict(Counter(c["label"] for j in judged if not j.get("error") for c in j.get("claims") or []))
        counts["judge_errors"] = sum(bool(j.get("error")) for j in judged)
        counts["not_judged"] = sum(r["id"] not in judgments for r in ok)
    return {
        "counts": counts,
        "metrics": _estimates(per_question),
        "by_type": {t: _estimates([q for r, q in zip(ok, per_question) if r["type"] == t]) for t in types},
        "efficiency": efficiency(ok),
    }
