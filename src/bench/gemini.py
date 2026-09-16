"""Gemini API client for the judge: JSON-schema output through generateContent, retries on rate limits, and an on-disk cache.

The API key is read from the environment and sent only in the request header; it is never cached, logged, or written into results.
generateContent is stateless (the Interactions API, by contrast, stores interactions by default).
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any, Callable, Dict, Optional

import requests

API_BASE = "https://generativelanguage.googleapis.com/v1beta"
RETRY_STATUS = {429, 500, 502, 503, 504}
MAX_RETRY_DELAY_S = 120.0


def _error_message(r: requests.Response) -> str:
    try:
        return r.json()["error"]["message"]
    except (ValueError, KeyError, TypeError):
        return r.text[:300]


def retry_delay(r: requests.Response) -> Optional[float]:
    """Wait time the API asks for: a google.rpc.RetryInfo detail such as {"retryDelay": "13s"}, or a Retry-After header."""
    try:
        for detail in r.json()["error"].get("details", []):
            if str(detail.get("@type", "")).endswith("RetryInfo") and str(detail.get("retryDelay", "")).endswith("s"):
                return min(MAX_RETRY_DELAY_S, float(detail["retryDelay"][:-1]))
    except (ValueError, KeyError, TypeError, AttributeError):
        pass
    header = r.headers.get("Retry-After")
    try:
        return min(MAX_RETRY_DELAY_S, float(header)) if header else None
    except ValueError:
        return None


class GeminiClient:
    def __init__(self, model: str, temperature: float = 1.0, thinking_level: Optional[str] = "low", max_output_tokens: int = 8192,
                 seed: Optional[int] = 7, timeout_s: int = 120, api_key_env: str = "GEMINI_API_KEY",
                 cache_dir: Path = Path("cache/judgments"), max_retries: int = 6, sleep: Callable[[float], None] = time.sleep):
        if not os.environ.get(api_key_env):
            raise RuntimeError(f"set the {api_key_env} environment variable (for example in ~/.zshrc) to use the Gemini judge")
        self.model = model
        self.temperature = temperature
        self.thinking_level = thinking_level
        self.max_output_tokens = max_output_tokens
        self.seed = seed
        self.timeout_s = timeout_s
        self.api_key_env = api_key_env
        self.cache_dir = Path(cache_dir)
        self.max_retries = max_retries
        self.sleep = sleep
        self.schema_field = "responseJsonSchema"  # falls back to responseSchema if the API rejects it

    def settings(self) -> Dict[str, Any]:
        return {"temperature": self.temperature, "thinking_level": self.thinking_level, "max_output_tokens": self.max_output_tokens, "seed": self.seed}

    def request_body(self, system: str, prompt: str, schema: Dict[str, Any]) -> Dict[str, Any]:
        config: Dict[str, Any] = {"temperature": self.temperature, "maxOutputTokens": self.max_output_tokens,
                                  "responseMimeType": "application/json", self.schema_field: schema}
        if self.seed is not None:
            config["seed"] = self.seed
        if self.thinking_level:
            config["thinkingConfig"] = {"thinkingLevel": self.thinking_level}
        return {"systemInstruction": {"parts": [{"text": system}]},
                "contents": [{"role": "user", "parts": [{"text": prompt}]}],
                "generationConfig": config}

    def complete(self, system: str, prompt: str, schema: Dict[str, Any]) -> Dict[str, Any]:
        key = hashlib.sha256(json.dumps({"model": self.model, "system": system, "prompt": prompt, "schema": schema, "settings": self.settings()},
                                        sort_keys=True).encode("utf-8")).hexdigest()
        path = self.cache_dir / key[:2] / f"{key}.json"
        if path.exists():
            return {**json.loads(path.read_text(encoding="utf-8")), "cache_hit": True}

        url = f"{API_BASE}/models/{self.model}:generateContent"
        started = time.perf_counter()
        response = None
        for attempt in range(self.max_retries + 1):
            headers = {"x-goog-api-key": os.environ.get(self.api_key_env, ""), "Content-Type": "application/json"}
            try:
                response = requests.post(url, headers=headers, json=self.request_body(system, prompt, schema), timeout=self.timeout_s)
            except requests.RequestException as e:
                if attempt == self.max_retries:
                    return self._result("error", started, error={"type": e.__class__.__name__, "message": str(e)})
                self.sleep(min(60.0, 2.0 ** attempt))
                continue
            if response.status_code == 200:
                break
            message = _error_message(response)
            if response.status_code == 400 and self.schema_field == "responseJsonSchema" and "responseJsonSchema" in message:
                self.schema_field = "responseSchema"
                continue
            if response.status_code in RETRY_STATUS and attempt < self.max_retries:
                self.sleep(retry_delay(response) or min(60.0, 2.0 ** attempt))
                continue
            return self._result("error", started, error={"type": f"HTTP {response.status_code}", "message": message})

        payload = response.json()
        meta = payload.get("usageMetadata") or {}
        usage = {"prompt_tokens": meta.get("promptTokenCount"), "output_tokens": meta.get("candidatesTokenCount"), "thinking_tokens": meta.get("thoughtsTokenCount")}
        candidates = payload.get("candidates") or []
        if not candidates:
            reason = (payload.get("promptFeedback") or {}).get("blockReason")
            return self._result("error", started, usage=usage, model_version=payload.get("modelVersion"),
                                error={"type": "NoCandidates", "message": f"no candidates (block reason: {reason})"})
        candidate = candidates[0]
        finish = candidate.get("finishReason")
        text = "".join(p.get("text", "") for p in (candidate.get("content") or {}).get("parts", []) if not p.get("thought"))
        try:
            data = json.loads(text)
        except ValueError:
            return self._result("error", started, usage=usage, model_version=payload.get("modelVersion"), finish_reason=finish,
                                error={"type": "InvalidJSON", "message": f"finish reason {finish}; text starts {text[:120]!r}"})

        result = self._result("ok", started, data=data, usage=usage, model_version=payload.get("modelVersion"), finish_reason=finish)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps({k: v for k, v in result.items() if k != "cache_hit"}, ensure_ascii=False), encoding="utf-8")
        tmp.replace(path)
        return result

    @staticmethod
    def _result(status: str, started: float, data: Any = None, usage: Optional[Dict[str, Any]] = None, model_version: Optional[str] = None,
                finish_reason: Optional[str] = None, error: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Failed calls keep their token usage, so their cost still counts; only successes are cached."""
        return {"status": status, "data": data, "usage": usage or {}, "model_version": model_version, "finish_reason": finish_reason,
                "wall_ms": round((time.perf_counter() - started) * 1000), "cache_hit": False, "error": error}
