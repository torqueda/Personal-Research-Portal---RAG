"""Benchmark configuration: load a YAML file over the defaults, validate it, and fingerprint it."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List

import yaml

COURSE_SKIP_SECTIONS = [
    "references", "introduction", "related work", "bibliography", "acknowledgements",
    "acknowledgments", "appendix", "supplementary material", "supplementary materials",
]

DEFAULTS: Dict[str, Any] = {
    "name": None,
    "description": "",
    "corpus": {
        "version": "v2",
        "manifest": "data/manifest/Corpus.csv",
        "lock": "data/manifest/corpus.lock.csv",
        "processed_dir": "data/processed",
    },
    "chunking": {
        "strategy": "section",       # section: course heuristics; fixed: windows that ignore section boundaries
        "size_chars": 3200,
        "overlap_chars": 400,
        "min_chars": 300,
    },
    "embedding": {
        "model": "sentence-transformers/all-MiniLM-L6-v2",
        "revision": None,            # required: a Hugging Face commit hash
        "query_prefix": "",
        "passage_prefix": "",
        "batch_size": 64,
    },
    "retrieval": {
        "method": "dense",           # dense | bm25 | hybrid (reciprocal rank fusion)
        "k": 5,
        "candidate_k": 40,
        "score_filter": True,        # keep dense candidates scoring >= max(ratio * top, top - abs_delta)
        "min_score_ratio": 0.90,
        "min_score_abs_delta": 0.05,
        "lexical_boost": 0.15,       # 0 disables the token-overlap boost
        "rrf_k": 60,
        "reranker": None,            # cross-encoder model id, or null
        "reranker_revision": None,
        "rerank_candidates": 20,
    },
    "prompt": {
        "variant": "course",
        "skip_sections": COURSE_SKIP_SECTIONS,
        "max_evidence_chars": 1400,  # null keeps whole chunks
        "strict_retry": True,
    },
    "generation": {
        "provider": "ollama",
        "model": "llama3.2:latest",
        "base_url": "http://localhost:11434",
        "num_ctx": 4096,
        "num_predict": 512,
        "temperature": 0.2,
        "seed": 7,
        "timeout_s": 180,
    },
}

CHOICES = {
    ("chunking", "strategy"): {"section", "fixed"},
    ("retrieval", "method"): {"dense", "bm25", "hybrid"},
    ("prompt", "variant"): {"course", "quote_then_answer", "one_citation_per_claim", "abstention_fix"},  # src/bench/prompts.py
    ("generation", "provider"): {"ollama", "gemini"},  # src/bench/generation.py
}


class ConfigError(ValueError):
    pass


def _merge(base: Dict[str, Any], override: Dict[str, Any], path: str = "") -> Dict[str, Any]:
    merged = copy.deepcopy(base)
    for key, value in (override or {}).items():
        where = f"{path}{key}"
        if key not in base:
            raise ConfigError(f"unknown config key: {where}")
        if isinstance(base[key], dict):
            if not isinstance(value, dict):
                raise ConfigError(f"{where} must be a mapping")
            merged[key] = _merge(base[key], value, where + ".")
        else:
            merged[key] = value
    return merged


def validate(cfg: Dict[str, Any]) -> None:
    errors: List[str] = []
    for (section, key), allowed in CHOICES.items():
        if cfg[section][key] not in allowed:
            errors.append(f"{section}.{key} must be one of {sorted(allowed)}, got {cfg[section][key]!r}")
    ch, ret, gen = cfg["chunking"], cfg["retrieval"], cfg["generation"]
    for where, value in (("chunking.size_chars", ch["size_chars"]), ("chunking.min_chars", ch["min_chars"]),
                         ("retrieval.k", ret["k"]), ("retrieval.candidate_k", ret["candidate_k"]),
                         ("generation.num_ctx", gen["num_ctx"]), ("generation.num_predict", gen["num_predict"])):
        if not isinstance(value, int) or value <= 0:
            errors.append(f"{where} must be a positive integer")
    if not isinstance(ch["overlap_chars"], int) or not 0 <= ch["overlap_chars"] < ch["size_chars"]:
        errors.append("chunking.overlap_chars must be >= 0 and smaller than chunking.size_chars")
    if isinstance(ret["k"], int) and isinstance(ret["candidate_k"], int) and ret["k"] > ret["candidate_k"]:
        errors.append("retrieval.k must not exceed retrieval.candidate_k")
    if ret["reranker"] and not ret["reranker_revision"]:
        errors.append("retrieval.reranker_revision is required when a reranker is set")
    mec = cfg["prompt"]["max_evidence_chars"]
    if mec is not None and (not isinstance(mec, int) or mec <= 0):
        errors.append("prompt.max_evidence_chars must be a positive integer or null")
    if not cfg["embedding"]["revision"]:
        errors.append("embedding.revision is required (pin the Hugging Face commit so runs are reproducible)")
    if gen["seed"] is None:
        errors.append("generation.seed is required")
    if gen["num_predict"] >= gen["num_ctx"]:
        errors.append("generation.num_predict must be smaller than generation.num_ctx")
    if errors:
        raise ConfigError("; ".join(errors))


def _deep_update(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_update(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def _load_raw(path: Path, seen: tuple = ()) -> Dict[str, Any]:
    """The YAML mapping at path, layered over the config it `extends` (a path relative to this file), if any."""
    path = path.resolve()
    if path in seen:
        raise ConfigError(f"config inheritance loop at {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ConfigError(f"{path} must contain a mapping")
    parent = raw.pop("extends", None)
    if parent:
        base = _load_raw(path.parent / parent, seen + (path,))
        base.pop("name", None)
        base.pop("description", None)
        raw = _deep_update(base, raw)
    return raw


def load_config(path: Path | str) -> Dict[str, Any]:
    path = Path(path)
    cfg = _merge(DEFAULTS, _load_raw(path))
    cfg["name"] = cfg["name"] or path.stem
    validate(cfg)
    return cfg


def fingerprint(cfg: Dict[str, Any], sections: List[str] | None = None) -> str:
    """Stable 12-character hash of the settings that affect results (optionally only some sections)."""
    keep = sections or [k for k in cfg if k not in ("name", "description")]
    payload = json.dumps({k: cfg[k] for k in keep}, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]
