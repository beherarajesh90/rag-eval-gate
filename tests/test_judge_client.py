"""Gemini client for the judge (P2b): REST, key in a header, cached, paced, capped. No network in tests."""

import json

import httpx
import pytest

from evals.judge.gemini import BudgetExceeded, GeminiClient, JudgeCache, JudgeError

SCHEMA = {"type": "OBJECT", "properties": {"ok": {"type": "BOOLEAN"}}, "required": ["ok"]}
KEY = "secret-key-value-123"


def _reply(payload, status=200, usage=None):
    body = {"candidates": [{"content": {"parts": [{"text": json.dumps(payload)}]}, "finishReason": "STOP"}],
            "usageMetadata": usage or {"promptTokenCount": 10, "candidatesTokenCount": 5}}
    return httpx.Response(status, json=body)


def _client(handler, tmp_path, **kw):
    http = httpx.Client(transport=httpx.MockTransport(handler))
    return GeminiClient(api_key=KEY, model="gemini-test", http=http, cache=JudgeCache(tmp_path / "c.jsonl"),
                        min_interval=0, sleep=lambda s: None, **kw)


def test_sends_the_key_in_a_header_not_the_url_and_asks_for_json_at_temperature_zero(tmp_path):
    seen = {}

    def handler(req):
        seen.update(url=str(req.url), key=req.headers.get("x-goog-api-key"), body=json.loads(req.content))
        return _reply({"ok": True})

    out = _client(handler, tmp_path).generate_json("Is it ok?", SCHEMA)
    assert out == {"ok": True}
    assert KEY not in seen["url"] and seen["key"] == KEY and "gemini-test:generateContent" in seen["url"]
    cfg = seen["body"]["generationConfig"]
    assert cfg["temperature"] == 0 and cfg["responseMimeType"] == "application/json" and cfg["responseSchema"] == SCHEMA


def test_a_repeat_call_is_served_from_the_cache_and_not_counted(tmp_path):
    calls = []

    def handler(req):
        calls.append(1)
        return _reply({"ok": True})

    c = _client(handler, tmp_path)
    c.generate_json("same", SCHEMA)
    c.generate_json("same", SCHEMA)
    assert len(calls) == 1 and c.live_calls == 1 and c.cache_hits == 1
    fresh = _client(handler, tmp_path)  # a new process reads the same cache file
    fresh.generate_json("same", SCHEMA)
    assert len(calls) == 1


def test_the_cache_key_changes_with_prompt_model_and_schema(tmp_path):
    calls = []

    def handler(req):
        calls.append(1)
        return _reply({"ok": True})

    c = _client(handler, tmp_path)
    c.generate_json("a", SCHEMA)
    c.generate_json("b", SCHEMA)
    c.generate_json("a", {**SCHEMA, "description": "x"})
    assert len(calls) == 3


def test_errors_are_not_cached_and_never_contain_the_key(tmp_path):
    state = {"n": 0}

    def handler(req):
        state["n"] += 1
        if state["n"] == 1:
            return httpx.Response(429, json={"error": {"message": f"quota for {KEY} exceeded", "status": "RESOURCE_EXHAUSTED"}})
        return _reply({"ok": False})

    c = _client(handler, tmp_path)
    with pytest.raises(JudgeError) as exc:
        c.generate_json("q", SCHEMA)
    assert KEY not in str(exc.value) and "429" in str(exc.value) and exc.value.rate_limited
    assert c.generate_json("q", SCHEMA) == {"ok": False}  # the failure was not cached


def test_network_and_server_errors_become_judge_errors(tmp_path):
    def boom(req):
        raise httpx.ConnectError(f"cannot reach host with {KEY}")

    with pytest.raises(JudgeError) as exc:
        _client(boom, tmp_path).generate_json("q", SCHEMA)
    assert KEY not in str(exc.value)
    with pytest.raises(JudgeError, match="500"):
        _client(lambda r: httpx.Response(500, text="oops"), tmp_path).generate_json("q", SCHEMA)


def test_a_blocked_or_unparseable_reply_is_an_error(tmp_path):
    blocked = httpx.Response(200, json={"promptFeedback": {"blockReason": "SAFETY"}})
    with pytest.raises(JudgeError, match="blocked|no candidates"):
        _client(lambda r: blocked, tmp_path).generate_json("q", SCHEMA)
    garbled = httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": "not json"}]}}]})
    with pytest.raises(JudgeError, match="not valid JSON"):
        _client(lambda r: garbled, tmp_path).generate_json("q", SCHEMA)


def test_the_call_cap_stops_the_run_before_the_next_live_call(tmp_path):
    c = _client(lambda r: _reply({"ok": True}), tmp_path, max_calls=2)
    c.generate_json("1", SCHEMA)
    c.generate_json("2", SCHEMA)
    with pytest.raises(BudgetExceeded):
        c.generate_json("3", SCHEMA)
    c.generate_json("1", SCHEMA)  # a cache hit costs nothing, so it still works


def test_calls_are_spaced_by_the_minimum_interval(tmp_path):
    sleeps, now = [], [100.0]
    http = httpx.Client(transport=httpx.MockTransport(lambda r: _reply({"ok": True})))
    c = GeminiClient(api_key=KEY, model="m", http=http, cache=JudgeCache(tmp_path / "c.jsonl"), min_interval=4.0,
                     sleep=lambda s: (sleeps.append(s), now.__setitem__(0, now[0] + s)), clock=lambda: now[0])
    c.generate_json("a", SCHEMA)
    c.generate_json("b", SCHEMA)
    assert sleeps == [4.0]


def test_token_usage_is_totalled(tmp_path):
    c = _client(lambda r: _reply({"ok": True}, usage={"promptTokenCount": 100, "candidatesTokenCount": 7}), tmp_path)
    c.generate_json("a", SCHEMA)
    c.generate_json("b", SCHEMA)
    assert c.tokens_in == 200 and c.tokens_out == 14
