"""The pipeline the portal runs: a benchmark config (configs/v2.yaml by default) answering one question at a time.

It reuses the benchmark harness end to end (index cache, retriever, reranker, prompt variant, trust gate and
generator), so the portal answers with exactly the system a config describes. The config names the generator:
Ollama on this machine (configs/v2.yaml; nothing leaves it) or a Gemini model through the API
(configs/v2_gemini.yaml; needs GEMINI_API_KEY). The public demo serves configs/demo_open.yaml.

Environment variables (all optional):
    PORTAL_CONFIG        benchmark config to serve (default configs/v2.yaml)
    PORTAL_MODE          local | hosted (default local). Hosted logs no question text, writes no thread log, and
                         stops after PORTAL_DAILY_LIMIT questions per UTC day (default 100).
    PORTAL_USAGE_DIR     where usage records are written (default logs/usage)
"""
from __future__ import annotations

import json
import os
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.bench.config import load_config
from src.bench.corpus import SentenceTransformerEmbedder, load_or_build_index
from src.bench.generation import make_generator
from src.bench.prompts import VARIANTS
from src.bench.retrieval import Retriever
from src.bench.run import generation_record
from src.query import answer_with_citations, build_manifest_map

DEFAULT_CONFIG = "configs/v2.yaml"
USAGE_DIR = Path("logs/usage")
BOOT_ID = f"{datetime.now(timezone.utc):%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:6]}"


def portal_mode() -> str:
    mode = os.environ.get("PORTAL_MODE", "local").strip().lower()
    if mode not in ("local", "hosted"):
        raise ValueError(f"PORTAL_MODE must be local or hosted, got {mode!r}")
    return mode


def daily_limit() -> int:
    return int(os.environ.get("PORTAL_DAILY_LIMIT", "100"))


def usage_dir() -> Path:
    return Path(os.environ.get("PORTAL_USAGE_DIR", str(USAGE_DIR)))


class DailyLimitReached(RuntimeError):
    pass


class Pipeline:
    def __init__(self, config_path: str | Path = DEFAULT_CONFIG, mode: Optional[str] = None, cache_dir: Path = Path("cache"),
                 log: Any = print):
        self.config_path = str(config_path)
        self.cfg = load_config(config_path)
        self.mode = mode or portal_mode()
        g = self.cfg["generation"]
        self.model, self.provider = g["model"], g["provider"]
        self.client = make_generator(g, cache_dir=Path(cache_dir) / "generations")
        self._embedder: Optional[SentenceTransformerEmbedder] = None
        self.bundle = load_or_build_index(self.cfg, self.embedder, cache_dir=Path(cache_dir) / "index", log=log)
        self.retriever = Retriever(self.cfg["retrieval"], self.bundle, self.embedder, self.cfg["embedding"]["query_prefix"])
        self.retriever.warm_up()
        self.manifest_map = build_manifest_map(Path(self.cfg["corpus"]["manifest"]))
        self.variant = VARIANTS[self.cfg["prompt"]["variant"]]

    def embedder(self) -> SentenceTransformerEmbedder:
        if self._embedder is None:
            e = self.cfg["embedding"]
            self._embedder = SentenceTransformerEmbedder(e["model"], e["revision"], e["batch_size"])
        return self._embedder

    def describe(self) -> Dict[str, Any]:
        ret = self.cfg["retrieval"]
        return {"config": self.cfg["name"], "description": self.cfg["description"], "mode": self.mode, "provider": self.provider,
                "model": self.model, "k": ret["k"], "reranker": ret["reranker"], "chunks": len(self.bundle.chunks),
                "documents": len({c["source_id"] for c in self.bundle.chunks})}

    def search(self, question: str) -> List[Dict[str, Any]]:
        return self.retriever.search(question)

    def ask(self, question: str, thread_id: Optional[str] = None, log_dir: Optional[Path] = Path("logs")) -> Dict[str, Any]:
        """Answer one question; write the thread log (logs/query.jsonl) and a usage record."""
        if self.mode == "hosted" and count_today(usage_dir(), mode="hosted") >= daily_limit():
            raise DailyLimitReached(f"the demo has answered its {daily_limit()} questions for today (UTC); please try again tomorrow")
        ts = datetime.now(timezone.utc).isoformat()
        started = time.perf_counter()
        results = self.retriever.search(question)
        retrieval_ms = round((time.perf_counter() - started) * 1000, 1)
        prompt_cfg = self.cfg["prompt"]
        out = answer_with_citations(
            question, results, self.client.generate, self.manifest_map,
            temperature=self.cfg["generation"]["temperature"], max_evidence_chars=prompt_cfg["max_evidence_chars"],
            skip_sections=set(prompt_cfg["skip_sections"]), strict_retry=prompt_cfg["strict_retry"], **self.variant.contract(),
        )
        gen = generation_record(out, self.cfg["generation"], self.variant.abstains)
        total_ms = round((time.perf_counter() - started) * 1000, 1)
        errors = [a["error"] for a in gen["attempts"] if a["status"] != "ok"]

        usage = {
            "ts": ts, "boot_id": BOOT_ID, "mode": self.mode, "config": self.cfg["name"], "provider": self.provider, "model": self.model,
            "question_chars": len(question),
            "total_ms": total_ms, "retrieval_ms": retrieval_ms, "generation_ms": gen["latency_ms"],
            "cache_hit": gen["cache_hits"] == len(gen["attempts"]) and bool(gen["attempts"]),
            "abstained": gen["abstained"], "abstain_reason": gen["abstain_reason"], "retry_used": gen["retry_used"],
            # citation check: did the first draft fail it (missing or out-of-evidence citations), and did the gate block the final answer?
            "citation_check_failed_first": bool(out["invalid1"] or not out["valid1"]) and not self.variant.abstains(out["answer1"]),
            "citation_check_blocked": gen["abstain_reason"] in ("invalid_citations", "no_valid_citations"),
            "cited": len(gen["valid"]), "invalid_citations": len(gen["invalid"]),
            "prompt_tokens": gen["prompt_tokens"], "answer_tokens": gen["answer_tokens"],
            "error": errors[0]["type"] if errors else None,
        }
        if self.mode == "local":  # the public demo keeps no question text
            usage["question"] = question
        log_usage(usage)

        log_entry = {
            "timestamp": ts, "thread_id": thread_id, "question": question, "k": self.cfg["retrieval"]["k"], "config": self.cfg["name"],
            "retrieval": {
                "embedding_model": self.cfg["embedding"]["model"], "reranker": self.cfg["retrieval"]["reranker"], "ms": retrieval_ms,
                "results": [{k: r.get(k) for k in ("rank", "score", "chunk_id", "source_id", "title", "section")} for r in results],
                "evidence": out["evidence"],
            },
            "generation": {
                "provider": self.provider, "model": self.model, "prompt_id": out["prompt_id"], "prompt_sha8": out["prompt_sha8"],
                "prompt_variant": self.variant.name, "temperature": self.cfg["generation"]["temperature"],
                "retry_used": out["retry_used"], "system_warnings": out["system_warnings"], "latency_ms": gen["latency_ms"],
                "answer": out["answer"],
                "citation_validation": {"allowed_chunk_ids": sorted(out["allowed_chunk_ids"]), "cited_chunk_ids": out["cited_chunk_ids"],
                                        "valid_citations": out["valid_citations"], "invalid_citations": out["invalid_citations"]},
            },
        }
        if log_dir is not None and self.mode == "local":
            Path(log_dir).mkdir(parents=True, exist_ok=True)
            with (Path(log_dir) / "query.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(log_entry, ensure_ascii=False) + "\n")

        return {"answer": out["answer"], "answer_text": out["answer_text"], "evidence": out["evidence"],
                "cited_chunk_ids": out["cited_chunk_ids"], "valid_citations": out["valid_citations"],
                "invalid_citations": out["invalid_citations"], "system_warnings": out["system_warnings"],
                "usage": usage, "log_entry": log_entry}


# ---------------------------------------------------------------- usage log

def usage_file(directory: Optional[Path] = None) -> Path:
    """One file per server start, so a restarted (or synced) server never rewrites another start's records."""
    return Path(directory or usage_dir()) / f"usage-{BOOT_ID}.jsonl"


def log_usage(record: Dict[str, Any], directory: Optional[Path] = None) -> None:
    path = usage_file(directory)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def read_usage(directory: Optional[Path] = None) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for path in sorted(Path(directory or usage_dir()).glob("usage-*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:  # a line cut off by a crash
                    continue
    return sorted(rows, key=lambda r: r.get("ts", ""))


def count_today(directory: Optional[Path] = None, mode: Optional[str] = None) -> int:
    today = datetime.now(timezone.utc).date().isoformat()
    return sum(1 for r in read_usage(directory) if r.get("ts", "").startswith(today) and (mode is None or r.get("mode") == mode))


def summarize_usage(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Headline numbers for the Status page. Latency counts only answers actually generated (cache hits excluded)."""
    def pct(values: List[float], q: float) -> Optional[float]:
        if not values:
            return None
        values = sorted(values)
        return values[min(len(values) - 1, int(round(q * (len(values) - 1))))]

    n = len(rows)
    timed = [r["total_ms"] for r in rows if not r.get("cache_hit") and not r.get("error") and r.get("total_ms") is not None]
    rate = lambda key: (sum(bool(r.get(key)) for r in rows) / n) if n else None  # noqa: E731
    days = sorted({r["ts"][:10] for r in rows if r.get("ts")})
    return {
        "queries": n, "days": len(days), "first": days[0] if days else None, "last": days[-1] if days else None,
        "timed": len(timed), "latency_p50_s": (pct(timed, 0.5) or 0) / 1000 if timed else None,
        "latency_p90_s": (pct(timed, 0.9) or 0) / 1000 if timed else None,
        "abstention_rate": rate("abstained"), "citation_check_failed_first_rate": rate("citation_check_failed_first"),
        "citation_check_blocked_rate": rate("citation_check_blocked"), "error_rate": rate("error"),
    }


def main(argv: Optional[List[str]] = None) -> None:
    """Build (or load) a config's index and download its models; with --ask, also answer one question."""
    import argparse

    ap = argparse.ArgumentParser(description=main.__doc__)
    ap.add_argument("--config", default=os.environ.get("PORTAL_CONFIG", DEFAULT_CONFIG))
    ap.add_argument("--mode", choices=("local", "hosted"), default=None)
    ap.add_argument("--ask", default=None, help="a question to answer once the pipeline is loaded")
    args = ap.parse_args(argv)
    started = time.perf_counter()
    pipeline = Pipeline(args.config, mode=args.mode)
    print(f"ready in {time.perf_counter() - started:.1f} s: {json.dumps(pipeline.describe())}")
    if args.ask:
        out = pipeline.ask(args.ask, log_dir=None)
        print(out["answer"])
        print(json.dumps({k: out["usage"][k] for k in ("total_ms", "retrieval_ms", "generation_ms", "abstained", "abstain_reason")}))


if __name__ == "__main__":
    main()
