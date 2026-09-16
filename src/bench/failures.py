"""Failure analysis (Phase 6): give each failed question one root cause, from its retrieval trace and its judgment.

    python -m src.bench.failures results/<run_id> [results/<run_id> ...]

Evidence problems are checked first, because they explain what the generator could and couldn't see. Writes
failures.jsonl next to each run and prints the counts per cause.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.bench.report import load_run

CAUSES = {
    "evidence_not_indexed": "No chunk contains the gold quote: a PDF or table extraction error, or a chunk the chunker dropped",
    "retrieval_miss": "No gold document in the top k",
    "right_document_wrong_chunk": "A gold document was retrieved, but not the chunk with the quote",
    "evidence_filtered": "The quote's chunk was retrieved, but the section filter or trimming kept the quote out of the prompt",
    "partial_evidence": "Only some of a multi-source question's evidence reached the prompt",
    "over_abstention": "The evidence was in the prompt, but the system abstained",
    "under_abstention": "Unanswerable, but the system answered",
    "accepted_false_premise": "Answered as if the false premise were true",
    "faulty_synthesis": "A synthesis question with all its evidence in the prompt, answered partly or wrongly",
    "unsupported_claim": "The answer makes claims its citations don't fully support",
    "misread_evidence": "The evidence was in the prompt and the claims are supported, but the answer is still partial or wrong",
    "unjudged": "No usable judgment, so correctness is unknown",
    "run_error": "The question failed to run",
}
MISSING_EVIDENCE = ("evidence_not_indexed", "retrieval_miss", "right_document_wrong_chunk", "evidence_filtered")


def evidence_stage(evidence: List[Dict[str, Any]]) -> Optional[str]:
    """How far the gold evidence got; None when all of it reached the prompt (or there is none)."""
    if not evidence:
        return None
    visible = [bool(e["in_prompt"]) for e in evidence]
    if all(visible):
        return None
    if any(visible):
        return "partial_evidence"
    if any(e["rank"] is not None for e in evidence):
        return "evidence_filtered"
    if any(e["source_rank"] is not None for e in evidence):
        return "right_document_wrong_chunk"
    if any(e["chunk_sets"] for e in evidence):
        return "retrieval_miss"
    return "evidence_not_indexed"


def classify(rec: Dict[str, Any], judgment: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """The question's root cause, or cause None when it succeeded."""
    out: Dict[str, Any] = {"id": rec["id"], "type": rec["type"], "cause": None, "verdict": None, "abstained": None,
                           "evidence_stage": evidence_stage(rec.get("evidence") or []), "unsupported_claims": 0, "claims": 0}
    if rec.get("error"):
        out["cause"] = "run_error"
        return out
    gen = rec.get("generation")
    if not gen:
        out["cause"] = "unjudged"
        return out
    usable = judgment if judgment and not judgment.get("error") else None
    verdict = usable["verdict"] if usable else ("abstained" if gen["abstained"] else None)
    labels = [c["label"] for c in (usable or {}).get("claims") or []]
    unsupported = sum(label in ("not_supported", "partially_supported") for label in labels)
    out.update(verdict=verdict, abstained=gen["abstained"], unsupported_claims=unsupported, claims=len(labels))
    stage = out["evidence_stage"]

    if not rec.get("answerable"):
        if not gen["abstained"] and verdict != "correct":
            out["cause"] = "under_abstention" if verdict else "unjudged"
        return out
    if gen["abstained"]:
        out["cause"] = stage or "over_abstention"
    elif verdict is None:
        out["cause"] = "unjudged"
    elif verdict == "correct":
        out["cause"] = "unsupported_claim" if unsupported else None
    elif stage in MISSING_EVIDENCE:
        out["cause"] = stage
    elif rec["type"] == "false_premise" and usable.get("premise_addressed") is False:
        out["cause"] = "accepted_false_premise"
    elif stage == "partial_evidence":
        out["cause"] = stage
    elif rec["type"] == "synthesis":
        out["cause"] = "faulty_synthesis"
    elif unsupported:
        out["cause"] = "unsupported_claim"
    else:
        out["cause"] = "misread_evidence"
    return out


def classify_run(records: List[Dict[str, Any]], judgments: Dict[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [classify(r, judgments.get(r["id"])) for r in records]


def main(argv: Optional[List[str]] = None) -> Dict[str, Counter]:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="results/<run_id> directories")
    args = ap.parse_args(argv)

    counts: Dict[str, Counter] = {}
    for path in map(Path, args.runs):
        run = load_run(path)
        rows = classify_run(run["records"], run["judgments"])
        (path / "failures.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        counts[run["summary"]["run_id"]] = Counter(r["cause"] for r in rows if r["cause"])

    names = list(counts)
    print("cause".ljust(28) + "".join(f"R{n + 1:<5}" for n in range(len(names))))
    for cause in CAUSES:
        if any(c.get(cause) for c in counts.values()):
            print(cause.ljust(28) + "".join(f"{counts[name].get(cause, 0):<6}" for name in names))
    for n, name in enumerate(names, 1):
        print(f"R{n}: {name} ({sum(counts[name].values())} failures)")
    return counts


if __name__ == "__main__":
    main()
