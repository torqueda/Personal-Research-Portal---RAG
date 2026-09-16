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
