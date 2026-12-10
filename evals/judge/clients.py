"""Build the judge client for either route, and name result files so the routes never mix.

The native route is the owner's free Gemini key. The OpenRouter route is paid and spend-capped; a
Google model sent through it is pinned to Google Vertex, with no reasoning setting. Google AI
Studio is avoided on purpose: the owner's own Google key is attached to the OpenRouter account for it, so
those calls are billed by Google directly, outside the OpenRouter key's limit. Its results are still a different series: compare them only with
each other, and measure noise and bias against a baseline made on the same route.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from evals.judge.gemini import GeminiClient, JudgeCache
from evals.judge.openrouter import OpenRouterClient

KEY_NAMES = {"gemini": "GEMINI_API_KEY", "openrouter": "OPENROUTER_API_KEY"}
_CACHE_FILES = {"gemini": "judge-cache.jsonl", "openrouter": "judge-cache-openrouter.jsonl"}


def file_tag(provider: str, model: str) -> str:
    name = model.split("/")[-1].replace(":", "-")
    return f"or-{name}" if provider == "openrouter" else name


def make_client(
    provider: str, api_key: str, model: str, *, cache_dir: Path, cached: bool = True, budget_usd: float = 0.0,
    **options: Any,
) -> GeminiClient:
    options.setdefault("retries", 3)
    cache = options.pop("cache", None)  # an explicit cache (the noise run's resume file) wins
    if cache is None and cached:
        cache = JudgeCache(cache_dir / _CACHE_FILES[provider])
    if provider == "gemini":
        return GeminiClient(api_key=api_key, model=model, cache=cache, **options)
    if model.startswith("google/"):
        options.setdefault("only_provider", "google-vertex")
        options.setdefault("reasoning", None)
    return OpenRouterClient(api_key, model, budget_usd=budget_usd, cache=cache, **options)
