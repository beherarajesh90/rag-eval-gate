"""One place to build a judge client for either route, and file names that keep the routes apart. No network."""

import json

import httpx

from evals.judge.clients import file_tag, make_client
from evals.judge.gemini import GeminiClient
from evals.judge.openrouter import OpenRouterClient


def test_results_from_the_two_routes_never_share_a_file_name():
    assert file_tag("gemini", "gemini-3.1-flash-lite") == "gemini-3.1-flash-lite"
    assert file_tag("openrouter", "google/gemini-3.1-flash-lite") == "or-gemini-3.1-flash-lite"
    assert file_tag("openrouter", "vendor/model:free") == "or-model-free"


def test_each_route_gets_its_own_client_and_cache_and_noise_runs_get_none(tmp_path):
    native = make_client("gemini", "k", "gemini-x", cache_dir=tmp_path)
    routed = make_client("openrouter", "k", "google/gemini-x", cache_dir=tmp_path, budget_usd=0.1)
    assert type(native) is GeminiClient and isinstance(routed, OpenRouterClient)
    assert native._cache.path != routed._cache.path
    assert make_client("openrouter", "k", "google/gemini-x", cache_dir=tmp_path, budget_usd=0.1, cached=False)._cache is None


def test_a_routed_gemini_model_is_pinned_to_vertex_with_no_reasoning_setting(tmp_path):
    seen = {}

    def handler(req):
        seen.update(json.loads(req.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": '{"ok": true}'}}], "usage": {}})

    client = make_client("openrouter", "k", "google/gemini-x", cache_dir=tmp_path, budget_usd=0.1, http=httpx.Client(transport=httpx.MockTransport(handler)))
    client.generate_json("q", {"type": "OBJECT", "properties": {"ok": {"type": "BOOLEAN"}}, "required": ["ok"]})
    assert seen["provider"]["only"] == ["google-vertex"] and "reasoning" not in seen
