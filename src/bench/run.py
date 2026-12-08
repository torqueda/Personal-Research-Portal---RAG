"""Run one benchmark config over the gold set and write results/<run_id>/.

    python -m src.bench.run --config configs/baseline.yaml --split dev
    python -m src.bench.run --config configs/baseline.yaml --gold data/eval/gold_v2_drafts.jsonl --split all --limit 10

Every question's result is written as soon as it finishes, together with its own error if it failed.
The test split needs --allow-test (never tune on it). Runs on unreviewed gold items are marked unverified.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from functools import reduce
from importlib import metadata
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import yaml

from src.bench.config import fingerprint, load_config
from src.bench.corpus import SentenceTransformerEmbedder, load_or_build_index
from src.bench.generation import OllamaClient, make_generator
from src.bench.mapping import MIN_RATIO, EvidenceMapper, evidence_rank, join_adjacent
from src.bench.metrics import summarize
from src.bench.prompts import VARIANTS, quotes_in
from src.bench.retrieval import Retriever
from src.gold import best_match, normalize
from src.query import answer_with_citations, build_evidence, build_manifest_map

# Code that can't change per_question.jsonl: the portal UI and the tools that grade, compare, or schedule runs
FINGERPRINT_EXCLUDES = ("src/app/", "src/bench/judge.py", "src/bench/gemini.py", "src/bench/grading.py", "src/bench/report.py",
                        "src/bench/sweep.py", "src/bench/failures.py", "src/bench/leaderboard.py")
PACKAGES = ("numpy", "faiss-cpu", "sentence-transformers", "transformers", "torch", "rank-bm25", "PyMuPDF", "PyYAML", "requests")


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--gold", default="data/eval/gold_v2.jsonl")
    ap.add_argument("--split", choices=("dev", "test", "all"), default="dev")
    ap.add_argument("--allow-test", action="store_true", help="required for any run that includes test items")
    ap.add_argument("--ids", default="", help="comma-separated item IDs to run")
    ap.add_argument("--limit", type=int, default=None, help="run only the first N selected items")
    ap.add_argument("--retrieval-only", action="store_true", help="skip generation (no Ollama needed)")
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--cache-dir", default="cache")
    return ap.parse_args(argv)


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def select_items(items: List[Dict[str, Any]], split: str, allow_test: bool, ids: List[str], limit: Optional[int]) -> List[Dict[str, Any]]:
    if ids:
        unknown = sorted(set(ids) - {i["id"] for i in items})
        if unknown:
            raise SystemExit(f"unknown item IDs: {', '.join(unknown)}")
        items = [i for i in items if i["id"] in ids]
    if split != "all":
        if not any("split" in i for i in items):
            raise SystemExit("the gold file has no split assignments; run scripts/split_gold.py --write, or pass --split all while developing on drafts")
        items = [i for i in items if i.get("split") == split]
    if any(i.get("split") == "test" for i in items) and not allow_test:
        raise SystemExit("this run includes test items; pass --allow-test only to confirm finalists (never tune on test)")
    return items[:limit] if limit else items


def gold_verified(items: List[Dict[str, Any]]) -> bool:
    """Accepted gold items carry a G### id and their reviewer as author; drafts don't."""
    return all(i["id"].startswith("G") and i.get("author") for i in items)


def quote_visible(quote: str, source_id: str, shown: List[Dict[str, Any]]) -> bool:
    """Whether the quote appears in the evidence text actually placed in the prompt."""
    q = normalize(quote)
    texts = [normalize(e["text"]) for e in sorted(shown, key=lambda e: e["chunk_id"]) if e["source_id"] == source_id]
    if any(best_match(q, t) >= MIN_RATIO for t in texts):
        return True
    return len(texts) > 1 and best_match(q, reduce(join_adjacent, texts)) >= MIN_RATIO


def _attempt(gen: Dict[str, Any]) -> Dict[str, Any]:
    return {k: gen.get(k) for k in ("status", "error", "wall_ms", "cache_hit")} | {"usage": gen.get("usage") or {}}


def generation_record(out: Dict[str, Any], gen_cfg: Dict[str, Any], abstains: Callable[[str], bool]) -> Dict[str, Any]:
    attempts = [_attempt(g) for g in (out["gen1"], out["gen2"]) if g is not None]
    budget = gen_cfg["num_ctx"] - gen_cfg["num_predict"]
    prompt_tokens = [a["usage"].get("prompt_eval_count") for a in attempts]
    answer_tokens = [a["usage"].get("eval_count") for a in attempts if a["usage"].get("eval_count") is not None]
    latencies = [a["wall_ms"] for a in attempts if a["wall_ms"] is not None]
    # Same order as the trust gate in answer_with_citations
    if abstains(out["answer_text"]):
        reason = "model"
    elif out["invalid_citations"]:
        reason = "invalid_citations"
    elif not out["valid_citations"]:
        reason = "no_valid_citations"
    else:
        reason = None
    return {
        "answer_text": out["answer_text"],
        "raw_text": out["raw_text"] if out["raw_text"] != out["answer_text"] else None,
        "first_answer_text": out["answer1"] if out["retry_used"] else None,
        "abstained": reason is not None,
        "abstain_reason": reason,
        "retry_used": out["retry_used"],
        "cited": out["cited_chunk_ids"],
        "valid": out["valid_citations"],
        "invalid": out["invalid_citations"],
        "warnings": out["system_warnings"],
        "attempts": attempts,
        "prompt_tokens": prompt_tokens[0],
        "answer_tokens": sum(answer_tokens) if answer_tokens else None,
        "latency_ms": sum(latencies) if latencies else None,
        "cache_hits": sum(bool(a["cache_hit"]) for a in attempts),
        "answer_truncated": any(a["usage"].get("done_reason") == "length" for a in attempts),
        "prompt_over_budget": any(t is not None and t > budget for t in prompt_tokens),
    }


def run_item(item: Dict[str, Any], cfg: Dict[str, Any], retriever: Retriever, mapper: EvidenceMapper,
             client: Optional[OllamaClient], manifest_map: Dict[str, Dict[str, str]]) -> Dict[str, Any]:
    rec: Dict[str, Any] = {k: item.get(k) for k in ("id", "type", "difficulty", "split", "answerable", "question")}
    rec.update(retrieval=None, evidence=[], prompt=None, generation=None, error=None)
    prompt_cfg = cfg["prompt"]
    skip_sections = set(prompt_cfg["skip_sections"])
    try:
        started = time.perf_counter()
        results = retriever.search(item["question"])
        rec["retrieval"] = {
            "ms": round((time.perf_counter() - started) * 1000, 1),
            "results": [{k: r.get(k) for k in ("rank", "chunk_id", "source_id", "section", "score", "combined_score")} for r in results],
        }
        ranks = {r["chunk_id"]: r["rank"] for r in results}
        source_ranks: Dict[str, int] = {}
        for r in results:
            source_ranks.setdefault(r["source_id"], r["rank"])

        _, shown, shown_ids = build_evidence(results, prompt_cfg["max_evidence_chars"], skip_sections)
        rec["prompt"] = {"chunk_ids": shown_ids, "evidence_chars": sum(len(e["text"]) for e in shown)}
        for ev in item.get("evidence") or []:
            sets = mapper.map(ev["source_id"], ev["quote"])
            rec["evidence"].append({
                "source_id": ev["source_id"], "page": ev.get("page"), "chunk_sets": sets,
                "rank": evidence_rank(sets, ranks), "source_rank": source_ranks.get(ev["source_id"]),
                "in_prompt": quote_visible(ev["quote"], ev["source_id"], shown),
            })

        if client is not None:
            variant = VARIANTS[prompt_cfg["variant"]]
            out = answer_with_citations(
                item["question"], results, client.generate, manifest_map,
                temperature=cfg["generation"]["temperature"], max_evidence_chars=prompt_cfg["max_evidence_chars"],
                skip_sections=skip_sections, strict_retry=prompt_cfg["strict_retry"], **variant.contract(),
            )
            rec["prompt"].update(prompt_id=out["prompt_id"], sha8=out["prompt_sha8"], chars=len(out["prompt"]))
            rec["generation"] = generation_record(out, cfg["generation"], variant.abstains)
            if variant.asks_for_quotes:  # are the quotes really in the evidence the model was shown?
                texts = {e["chunk_id"]: normalize(e["text"]) for e in shown}
                quotes = quotes_in(out["raw_text"])
                verified = sum(cid in texts and best_match(normalize(q), texts[cid]) >= MIN_RATIO for cid, q in quotes)
                rec["generation"]["quotes"] = {"total": len(quotes), "verified": int(verified)}
            failed = [a["error"] for a in rec["generation"]["attempts"] if a["status"] != "ok"]
            if failed:  # an infrastructure failure, not a model abstention
                rec["error"] = {"type": "GenerationError", "message": str(failed[0])}
    except Exception as e:
        rec["error"] = {"type": e.__class__.__name__, "message": str(e), "traceback": traceback.format_exc(limit=6)}
    return rec


def git_info() -> Dict[str, Any]:
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
        status = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True, check=True).stdout
        return {"commit": commit, "dirty": bool(status.strip())}
    except Exception:
        return {"commit": None, "dirty": None}


def code_fingerprint() -> Optional[str]:
    """Hash of the code that produces run results (plus requirements.txt), so a run can be matched to its code even from an uncommitted tree."""
    files = sorted(p for p in Path("src").rglob("*.py") if "__pycache__" not in p.parts and not p.as_posix().startswith(FINGERPRINT_EXCLUDES))
    files += [p for p in (Path("requirements.txt"),) if p.exists()]
    if not files:
        return None
    digest = hashlib.sha256()
    for path in files:
        digest.update(path.as_posix().encode("utf-8") + b"\0" + path.read_bytes())
    return digest.hexdigest()[:16]


def environment(cfg: Dict[str, Any], ollama: Optional[Dict[str, Any]], index_info: Dict[str, Any]) -> Dict[str, Any]:
    packages = {}
    for name in PACKAGES:
        try:
            packages[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            packages[name] = None
    try:
        ram_gb = round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30, 1)
    except (ValueError, OSError, AttributeError):
        ram_gb = None
    return {
        "python": sys.version.split()[0], "platform": platform.platform(), "machine": platform.machine(), "ram_gb": ram_gb,
        "packages": packages, "git": git_info(), "code_sha256": code_fingerprint(),
        "embedding": {"model": cfg["embedding"]["model"], "revision": cfg["embedding"]["revision"]},
        "index": {k: index_info.get(k) for k in ("key", "num_chunks", "dimension", "corpus")},
        "ollama": ollama,
    }


def progress_line(n: int, total: int, rec: Dict[str, Any]) -> str:
    parts = [f"[{n}/{total}] {rec['id']} {rec['type']}"]
    if rec.get("retrieval"):
        ranks = [e["rank"] for e in rec["evidence"]]
        parts.append(f"evidence ranks {ranks}" if ranks else "no evidence")
    gen = rec.get("generation")
    if gen:
        latency = f"{gen['latency_ms'] / 1000:.1f}s" if gen["latency_ms"] is not None else "-"
        state = f"abstained ({gen['abstain_reason']})" if gen["abstained"] else f"cited {len(gen['valid'])}"
        parts.append(f"{state}, {latency}{' cached' if gen['cache_hits'] == len(gen['attempts']) else ''}")
    if rec.get("error"):
        parts.append(f"ERROR {rec['error']['type']}: {rec['error']['message'][:120]}")
    return " | ".join(parts)


def main(argv: Optional[List[str]] = None) -> Path:
    args = parse_args(argv)
    cfg = load_config(args.config)
    gold_path = Path(args.gold)
    ids = [i.strip() for i in args.ids.split(",") if i.strip()]
    items = select_items(read_jsonl(gold_path), args.split, args.allow_test, ids, args.limit)
    if not items:
        raise SystemExit("no gold items selected")

    started = datetime.now(timezone.utc)
    run_id = args.run_id or f"{started:%Y%m%d-%H%M%S}_{cfg['name']}_{args.split}"
    out_dir = Path(args.results_dir) / run_id
    if out_dir.exists():
        raise SystemExit(f"{out_dir} already exists")

    client, ollama = None, None
    if not args.retrieval_only:
        g = cfg["generation"]
        if g["provider"] == "gemini":
            judge_model = (yaml.safe_load(Path("configs/judge.yaml").read_text(encoding="utf-8")) or {}).get("model")
            if g["model"] == judge_model:
                raise SystemExit(f"{g['model']} is also the judge (configs/judge.yaml); the generator must be a different model")
        if g["provider"] == "ollama":
            client = OllamaClient(g["model"], g["base_url"], g["num_ctx"], g["num_predict"], g["seed"], g["timeout_s"],
                                  cache_dir=Path(args.cache_dir) / "generations")
        else:
            client = make_generator(g, cache_dir=Path(args.cache_dir) / "generations")
        try:
            ollama = {"provider": g["provider"], "version": client.version(), "model": g["model"], "digest": client.model_digest()}
        except Exception as e:
            raise SystemExit(f"Ollama isn't usable at {g['base_url']} ({e}). Start it with `ollama serve`, or pass --retrieval-only.")

    embedders: Dict[str, SentenceTransformerEmbedder] = {}

    def get_embedder() -> SentenceTransformerEmbedder:
        if "model" not in embedders:
            e = cfg["embedding"]
            embedders["model"] = SentenceTransformerEmbedder(e["model"], e["revision"], e["batch_size"])
        return embedders["model"]

    bundle = load_or_build_index(cfg, get_embedder, cache_dir=Path(args.cache_dir) / "index")
    retriever = Retriever(cfg["retrieval"], bundle, get_embedder, cfg["embedding"]["query_prefix"])
    retriever.warm_up()
    mapper = EvidenceMapper(bundle.chunks)
    manifest_map = build_manifest_map(Path(cfg["corpus"]["manifest"]))

    out_dir.mkdir(parents=True)
    (out_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
    (out_dir / "environment.json").write_text(json.dumps(environment(cfg, ollama, bundle.info), indent=2), encoding="utf-8")
    verified = gold_verified(items)
    print(f"run {run_id}: {len(items)} items from {gold_path}{'' if verified else ' (UNVERIFIED: includes unreviewed items)'}", flush=True)

    records = []
    with (out_dir / "per_question.jsonl").open("w", encoding="utf-8") as f:
        for n, item in enumerate(items, 1):
            rec = run_item(item, cfg, retriever, mapper, client, manifest_map)
            records.append(rec)
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            print(progress_line(n, len(items), rec), flush=True)

    finished = datetime.now(timezone.utc)
    summary = {
        "run_id": run_id,
        "config": cfg["name"],
        "config_fingerprint": fingerprint(cfg),
        "retrieval_fingerprint": fingerprint(cfg, ["corpus", "chunking", "embedding", "retrieval"]),
        "mode": "retrieval_only" if args.retrieval_only else "full",
        "gold": {"path": str(gold_path), "sha256": hashlib.sha256(gold_path.read_bytes()).hexdigest(),
                 "verified": verified, "split": args.split, "ids": ids or None, "limit": args.limit},
        "started_at": started.isoformat(),
        "finished_at": finished.isoformat(),
        "wall_s": round((finished - started).total_seconds(), 1),
        "index_key": bundle.key,
        **summarize(records),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    m = summary["metrics"]
    shown = ", ".join(f"{k} {m[k]['mean']:.3f}" for k in ("evidence_recall", "mrr", "evidence_visible", "correct_abstention", "false_abstention") if k in m)
    print(f"wrote {out_dir} | errors {summary['counts']['errors']} | {shown}")
    return out_dir


if __name__ == "__main__":
    main()
