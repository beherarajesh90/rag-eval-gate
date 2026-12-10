"""OpenRouter client for a non-Google second labeler: key in a header, spend-capped. No network in tests."""

import json

import httpx
import pytest

from evals.judge.gemini import BudgetExceeded, GeminiClient, JudgeCache, JudgeError
from evals.judge.openrouter import OpenRouterClient, json_schema

SCHEMA = {"type": "OBJECT", "properties": {"claims": {"type": "ARRAY", "items": {"type": "STRING"}}, "ok": {"type": "BOOLEAN"}},
          "required": ["claims", "ok"], "propertyOrdering": ["claims", "ok"]}
KEY = "or-secret-value-123"


def _reply(payload, cost=0.001, provider="SomeHost", status=200):
    return httpx.Response(status, json={"provider": provider, "choices": [{"message": {"content": json.dumps(payload)}}],
                                        "usage": {"prompt_tokens": 100, "completion_tokens": 20, "cost": cost}})


def _client(handler, tmp_path, model="deepseek/some-flash", budget=1.0, **kw):
    http = httpx.Client(transport=httpx.MockTransport(handler))
    return OpenRouterClient(api_key=KEY, model=model, budget_usd=budget, http=http, cache=JudgeCache(tmp_path / "c.jsonl"),
                            min_interval=0, sleep=lambda s: None, **kw)


def test_schema_is_converted_to_strict_lowercase_json_schema_with_evidence_first():
    s = json_schema(SCHEMA)
    assert s["type"] == "object" and s["additionalProperties"] is False and list(s["properties"]) == ["claims", "ok"]
    assert s["properties"]["claims"] == {"type": "array", "items": {"type": "string"}}


def test_sends_the_key_in_a_header_and_asks_for_the_schema_at_temperature_zero(tmp_path):
    seen = {}

    def handler(req):
        seen.update(url=str(req.url), auth=req.headers.get("authorization"), body=json.loads(req.content))
        return _reply({"claims": [], "ok": True})

    assert _client(handler, tmp_path).generate_json("q", SCHEMA) == {"claims": [], "ok": True}
    assert KEY not in seen["url"] and seen["auth"] == f"Bearer {KEY}"
    body = seen["body"]
    assert body["temperature"] == 0 and body["response_format"]["json_schema"]["strict"] is True
    assert body["provider"] == {"require_parameters": True, "data_collection": "deny"}


def test_spend_is_totalled_and_the_budget_stops_the_run(tmp_path):
    c = _client(lambda r: _reply({"claims": [], "ok": True}, cost=0.03), tmp_path, budget=0.05)
    c.generate_json("a", SCHEMA)
    c.generate_json("b", SCHEMA)
    assert c.cost_usd == pytest.approx(0.06) and c.providers == {"SomeHost"}
    with pytest.raises(BudgetExceeded, match="budget"):
        c.generate_json("c", SCHEMA)
    c.generate_json("a", SCHEMA)  # a cache hit costs nothing


def test_a_paid_model_needs_a_budget_but_a_free_one_does_not(tmp_path):
    with pytest.raises(ValueError, match="budget"):
        _client(lambda r: _reply({}), tmp_path, budget=0.0)
    _client(lambda r: _reply({}), tmp_path, model="x/y:free", budget=0.0)


def test_errors_never_contain_the_key_and_an_error_body_with_status_200_is_an_error(tmp_path):
    with pytest.raises(JudgeError) as exc:
        _client(lambda r: httpx.Response(429, text=f"slow down {KEY}"), tmp_path).generate_json("q", SCHEMA)
    assert KEY not in str(exc.value) and exc.value.rate_limited
    body = httpx.Response(200, json={"error": {"code": 502, "message": f"upstream broke {KEY}"}})
    with pytest.raises(JudgeError) as exc:
        _client(lambda r: body, tmp_path).generate_json("q", SCHEMA)
    assert KEY not in str(exc.value) and exc.value.transient


def test_spend_on_the_owners_own_provider_key_still_counts_against_the_budget(tmp_path):
    reply = {"choices": [{"message": {"content": '{"claims": [], "ok": true}'}}],
             "usage": {"cost": 0, "is_byok": True, "cost_details": {"upstream_inference_cost": 0.04}}}
    c = _client(lambda r: httpx.Response(200, json=reply), tmp_path, budget=0.05)
    c.generate_json("a", SCHEMA)
    assert c.cost_usd == pytest.approx(0.04) and c.byok_calls == 1


def test_a_pinned_host_has_its_own_cache_key_and_an_unpinned_one_keeps_the_old_key(tmp_path):
    unpinned = _client(lambda r: _reply({}), tmp_path)
    vertex = _client(lambda r: _reply({}), tmp_path, only_provider="google-vertex")
    studio = _client(lambda r: _reply({}), tmp_path, only_provider="google-ai-studio")
    keys = {c._cache_key("q", SCHEMA) for c in (unpinned, vertex, studio)}
    assert len(keys) == 3
    assert unpinned._cache_key("q", SCHEMA) == GeminiClient._cache_key(unpinned, "q", SCHEMA)  # rows already cached still hit
