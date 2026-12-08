"""Ollama generation for benchmark runs: pinned options, recorded model digest and token usage, and an on-disk cache.

Cache entries are keyed by (model digest, prompt, options), so changing the model, the prompt, or any
sampling option misses the cache, while re-running an unchanged config costs nothing.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any, Dict, Optional

import requests

CACHE_DIR = Path("cache/generations")
USAGE_FIELDS = ("prompt_eval_count", "eval_count", "total_duration", "load_duration", "prompt_eval_duration", "eval_duration", "done_reason")


class OllamaClient:
    def __init__(self, model: str, base_url: str, num_ctx: int, num_predict: int, seed: int, timeout_s: int, cache_dir: Path = CACHE_DIR):
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.num_ctx = num_ctx
        self.num_predict = num_predict
        self.seed = seed
        self.timeout_s = timeout_s
        self.cache_dir = Path(cache_dir)
        self._digest: Optional[str] = None

    def version(self) -> str:
        r = requests.get(f"{self.base_url}/api/version", timeout=10)
        r.raise_for_status()
        return r.json().get("version", "")

    def model_digest(self) -> str:
        if self._digest is None:
            r = requests.get(f"{self.base_url}/api/tags", timeout=10)
            r.raise_for_status()
            digests = {m["name"]: m["digest"] for m in r.json().get("models", [])}
            tag = self.model if ":" in self.model else f"{self.model}:latest"
            if tag not in digests:
                raise RuntimeError(f"Ollama model {tag} is not available locally; pull it with: ollama pull {tag}")
            self._digest = digests[tag]
        return self._digest

    def options(self, temperature: float) -> Dict[str, Any]:
        return {"num_ctx": self.num_ctx, "num_predict": self.num_predict, "temperature": temperature, "seed": self.seed}

    def generate(self, prompt: str, temperature: float) -> Dict[str, Any]:
        options = self.options(temperature)
        key = hashlib.sha256(json.dumps({"digest": self.model_digest(), "prompt": prompt, "options": options}, sort_keys=True).encode("utf-8")).hexdigest()
        path = self.cache_dir / key[:2] / f"{key}.json"
        if path.exists():
            return {**json.loads(path.read_text(encoding="utf-8")), "cache_hit": True}

        started = time.perf_counter()
        try:
            r = requests.post(
                f"{self.base_url}/api/generate",
                json={"model": self.model, "prompt": prompt, "stream": False, "options": options},
                timeout=self.timeout_s,
            )
            r.raise_for_status()
            raw = r.json()
        except Exception as e:  # errors are returned, never cached
            return {"status": "error", "answer": "", "error": {"type": e.__class__.__name__, "message": str(e)}, "usage": {}, "wall_ms": None, "cache_hit": False}

        data = {
            "status": "ok",
            "answer": raw.get("response", ""),
            "error": None,
            "usage": {k: raw.get(k) for k in USAGE_FIELDS},
            "wall_ms": round((time.perf_counter() - started) * 1000),
            "cache_key": key,
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        tmp.replace(path)
        return {**data, "cache_hit": False}


class GeminiGenerator:
    """Answer generation through the Gemini API (generateContent), with the same interface and cache as OllamaClient.

    The answer generator must be a different model from the judge (configs/judge.yaml); src.bench.run checks this.
    Cache entries are keyed by (model, prompt, options). Rate-limit and server errors are retried; errors are never cached.
    The API key is read from GEMINI_API_KEY and is sent only in the request header.
    """

    API_KEY_ENV = "GEMINI_API_KEY"
    THINKING_LEVEL = "low"  # keeps cost and latency down: the task is to answer from five short excerpts

    def __init__(self, model: str, num_predict: int, seed: int, timeout_s: int, cache_dir: Path = CACHE_DIR, max_retries: int = 4):
        self.model = model
        self.num_predict = num_predict
        self.seed = seed
        self.timeout_s = timeout_s
        self.cache_dir = Path(cache_dir)
        self.max_retries = max_retries

    def version(self) -> str:
        return "gemini-api-v1beta"

    def model_digest(self) -> str:
        return self.model  # the API serves named model versions; the response's modelVersion is recorded per answer

    def options(self, temperature: float) -> Dict[str, Any]:
        return {"maxOutputTokens": self.num_predict, "temperature": temperature, "seed": self.seed,
                "thinkingConfig": {"thinkingLevel": self.THINKING_LEVEL}}

    def generate(self, prompt: str, temperature: float) -> Dict[str, Any]:
        import os

        from src.bench.gemini import API_BASE, RETRY_STATUS, _error_message, retry_delay

        options = self.options(temperature)
        key = hashlib.sha256(json.dumps({"digest": self.model, "prompt": prompt, "options": options}, sort_keys=True).encode("utf-8")).hexdigest()
        path = self.cache_dir / key[:2] / f"{key}.json"
        if path.exists():
            return {**json.loads(path.read_text(encoding="utf-8")), "cache_hit": True}
        api_key = os.environ.get(self.API_KEY_ENV, "")
        if not api_key:
            return {"status": "error", "answer": "", "error": {"type": "MissingAPIKey", "message": f"set {self.API_KEY_ENV}"},
                    "usage": {}, "wall_ms": None, "cache_hit": False}

        started = time.perf_counter()
        body = {"contents": [{"role": "user", "parts": [{"text": prompt}]}], "generationConfig": options}
        error = None
        for attempt in range(self.max_retries + 1):
            try:
                r = requests.post(f"{API_BASE}/models/{self.model}:generateContent", json=body, timeout=self.timeout_s,
                                  headers={"x-goog-api-key": api_key, "Content-Type": "application/json"})
            except requests.RequestException as e:
                error = {"type": e.__class__.__name__, "message": str(e)[:300]}
                time.sleep(min(30.0, 2.0 ** attempt))
                continue
            if r.status_code == 200:
                error = None
                break
            error = {"type": f"HTTP {r.status_code}", "message": _error_message(r)[:300]}
            if r.status_code not in RETRY_STATUS:
                break
            time.sleep(retry_delay(r) or min(30.0, 2.0 ** attempt))
        if error is not None:
            return {"status": "error", "answer": "", "error": error, "usage": {}, "wall_ms": round((time.perf_counter() - started) * 1000), "cache_hit": False}

        raw = r.json()
        candidate = (raw.get("candidates") or [{}])[0]
        meta = raw.get("usageMetadata") or {}
        finish = candidate.get("finishReason")
        data = {
            "status": "ok",
            "answer": "".join(p.get("text", "") for p in (candidate.get("content") or {}).get("parts", []) if not p.get("thought")),
            "error": None,
            "usage": {"prompt_eval_count": meta.get("promptTokenCount"), "eval_count": meta.get("candidatesTokenCount"),
                      "thinking_count": meta.get("thoughtsTokenCount"), "done_reason": "length" if finish == "MAX_TOKENS" else finish,
                      "model_version": raw.get("modelVersion")},
            "wall_ms": round((time.perf_counter() - started) * 1000),
            "cache_key": key,
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        tmp.replace(path)
        return {**data, "cache_hit": False}


def make_generator(gen_cfg: Dict[str, Any], cache_dir: Path = CACHE_DIR):
    """The generator a config names: Ollama on this machine, or a Gemini model through the API."""
    if gen_cfg["provider"] == "gemini":
        return GeminiGenerator(gen_cfg["model"], gen_cfg["num_predict"], gen_cfg["seed"], gen_cfg["timeout_s"], cache_dir=cache_dir)
    return OllamaClient(gen_cfg["model"], gen_cfg["base_url"], gen_cfg["num_ctx"], gen_cfg["num_predict"], gen_cfg["seed"],
                        gen_cfg["timeout_s"], cache_dir=cache_dir)
