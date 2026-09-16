"""Gemini client tests with a fake HTTP layer: request shape, response parsing, caching, retries, and failures."""
import json

import pytest
import requests

from src.bench import gemini
from src.bench.gemini import GeminiClient

SCHEMA = {"type": "object", "properties": {"verdict": {"type": "string"}}, "required": ["verdict"]}
FAKE_KEY = "fake-key-for-tests"


class FakeResponse:
    def __init__(self, status_code, payload, headers=None):
        self.status_code = status_code
        self.payload = payload
        self.headers = headers or {}
        self.text = json.dumps(payload)

    def json(self):
        return self.payload


def ok_payload(text='{"verdict": "correct"}', parts=None):
    return {"candidates": [{"content": {"parts": parts or [{"text": text}]}, "finishReason": "STOP"}],
            "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 5, "thoughtsTokenCount": 7},
            "modelVersion": "gemini-test-001"}


@pytest.fixture
def post(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", FAKE_KEY)
    calls, responses = [], []

    def fake_post(url, headers, json, timeout):
        calls.append({"url": url, "headers": headers, "json": json})
        item = responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    monkeypatch.setattr(gemini.requests, "post", fake_post)
    return calls, responses


def client(tmp_path, sleeps=None, **kwargs):
    return GeminiClient("gemini-test", cache_dir=tmp_path, sleep=(sleeps.append if sleeps is not None else lambda s: None), **kwargs)


def test_request_shape_parsing_and_cache(post, tmp_path):
    calls, responses = post
    responses.append(FakeResponse(200, ok_payload(parts=[{"text": "reasoning", "thought": True}, {"text": '{"verdict": '}, {"text": '"correct"}'}])))
    c = client(tmp_path)
    res = c.complete("system text", "prompt text", SCHEMA)
    assert res["status"] == "ok" and res["data"] == {"verdict": "correct"} and res["cache_hit"] is False
    assert res["usage"] == {"prompt_tokens": 10, "output_tokens": 5, "thinking_tokens": 7}
    assert res["model_version"] == "gemini-test-001" and res["finish_reason"] == "STOP"

    sent = calls[0]
    assert sent["url"] == "https://generativelanguage.googleapis.com/v1beta/models/gemini-test:generateContent"
    assert sent["headers"]["x-goog-api-key"] == FAKE_KEY and FAKE_KEY not in sent["url"]
    config = sent["json"]["generationConfig"]
    assert config["responseMimeType"] == "application/json" and config["responseJsonSchema"] == SCHEMA
    assert config["thinkingConfig"] == {"thinkingLevel": "low"} and config["seed"] == 7 and config["temperature"] == 1.0
    assert sent["json"]["systemInstruction"]["parts"][0]["text"] == "system text"
    assert sent["json"]["contents"] == [{"role": "user", "parts": [{"text": "prompt text"}]}]

    again = c.complete("system text", "prompt text", SCHEMA)
    assert again["cache_hit"] is True and again["data"] == {"verdict": "correct"} and len(calls) == 1
    assert not any(FAKE_KEY in p.read_text() for p in tmp_path.rglob("*.json"))
    responses.append(FakeResponse(200, ok_payload()))
    client(tmp_path, thinking_level="high").complete("system text", "prompt text", SCHEMA)
    assert len(calls) == 2


def test_retries_rate_limits_with_the_requested_delay(post, tmp_path):
    calls, responses = post
    retry_info = {"error": {"code": 429, "message": "quota", "details": [{"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "13s"}]}}
    responses += [FakeResponse(429, retry_info), FakeResponse(503, {"error": {"message": "busy"}}), FakeResponse(200, ok_payload())]
    sleeps = []
    assert client(tmp_path, sleeps).complete("s", "p", SCHEMA)["status"] == "ok"
    assert sleeps == [13.0, 2.0] and len(calls) == 3


def test_falls_back_to_response_schema(post, tmp_path):
    calls, responses = post
    responses += [FakeResponse(400, {"error": {"message": 'Invalid JSON payload received. Unknown name "responseJsonSchema"'}}), FakeResponse(200, ok_payload())]
    assert client(tmp_path).complete("s", "p", SCHEMA)["status"] == "ok"
    assert "responseSchema" in calls[1]["json"]["generationConfig"] and "responseJsonSchema" not in calls[1]["json"]["generationConfig"]


def test_failures_are_reported_with_usage_and_not_cached(post, tmp_path):
    calls, responses = post
    responses += [FakeResponse(200, ok_payload(text='{"verdict": "cor')), FakeResponse(200, ok_payload())]
    c = client(tmp_path)
    bad = c.complete("s", "p", SCHEMA)
    assert bad["status"] == "error" and bad["error"]["type"] == "InvalidJSON" and bad["usage"]["thinking_tokens"] == 7
    assert c.complete("s", "p", SCHEMA)["status"] == "ok" and len(calls) == 2

    responses.append(FakeResponse(403, {"error": {"message": "API key not valid"}}))
    denied = c.complete("s", "other", SCHEMA)
    assert denied["error"] == {"type": "HTTP 403", "message": "API key not valid"}

    responses.append(FakeResponse(200, {"promptFeedback": {"blockReason": "SAFETY"}, "usageMetadata": {"promptTokenCount": 4}}))
    assert "SAFETY" in c.complete("s", "blocked", SCHEMA)["error"]["message"]

    responses += [requests.ConnectionError("down")] * 3
    down = client(tmp_path, max_retries=2).complete("s", "offline", SCHEMA)
    assert down["status"] == "error" and down["error"]["type"] == "ConnectionError"


def test_missing_key_is_a_setup_error(monkeypatch, tmp_path):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        GeminiClient("gemini-test", cache_dir=tmp_path)
