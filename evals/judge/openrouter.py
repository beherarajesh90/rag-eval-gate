"""OpenRouter over REST, for a second labeler that is not made by Google (D23).

Same behaviour as `GeminiClient` (cache, pacing, attempt cap, retry of transient errors, never of a
429), plus a spend budget: a paid model cannot be called without one, and no new request is sent once
the money reported by OpenRouter reaches it. Providers must honour the schema and must not collect
the prompts. The key goes in the Authorization header only and never into an error message.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

import httpx

from evals.judge.gemini import BudgetExceeded, GeminiClient, JudgeError, _strip_fences

API = "https://openrouter.ai/api/v1/chat/completions"


def json_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Gemini's schema dialect to strict JSON Schema, keeping the property order (evidence before verdicts)."""
    out: dict[str, Any] = {"type": schema["type"].lower()}
    if "items" in schema:
        out["items"] = json_schema(schema["items"])
    if "properties" in schema:
        out["properties"] = {k: json_schema(v) for k, v in schema["properties"].items()}
        out["required"] = schema["required"]
        out["additionalProperties"] = False
    return out


class OpenRouterClient(GeminiClient):
    def __init__(
        self, api_key: str, model: str, budget_usd: float = 0.0, reasoning: dict[str, str] | None = {"effort": "low"},
        only_provider: str = "", **kwargs: Any,
    ) -> None:
        if not model.endswith(":free") and budget_usd <= 0:
            raise ValueError(f"{model} is a paid model: give it a budget in US dollars")
        kwargs.setdefault("http", httpx.Client(timeout=180.0))  # reasoning models can take a minute
        super().__init__(api_key, model, **kwargs)
        self._budget = budget_usd
        self._reasoning = reasoning
        self._only_provider = only_provider
        self.cost_usd = 0.0  # includes what the provider charges the owner directly on a bring-your-own-key call
        self.byok_calls = 0
        self.providers: set[str] = set()
        self._last_provider = ""

    def _cache_key(self, prompt: str, schema: dict[str, Any]) -> str:
        """A pinned host is part of the request: replies from another host must not be replayed as its own."""
        key = super()._cache_key(prompt, schema)
        return hashlib.sha256(f"{key}:{self._only_provider}".encode()).hexdigest() if self._only_provider else key

    def _cache_extra(self) -> dict[str, str]:
        return {"provider": self._last_provider}

    def _check_cap(self) -> None:
        super()._check_cap()
        if self._budget and self.cost_usd >= self._budget:
            raise BudgetExceeded(f"budget of ${self._budget:.2f} reached (spent ${self.cost_usd:.4f})")

    def _call(self, prompt: str, schema: dict[str, Any]) -> dict[str, Any]:
        body = {
            "model": self.model,
            "temperature": 0,
            "max_tokens": 8000,
            "provider": {"require_parameters": True, "data_collection": "deny"}
            | ({"only": [self._only_provider]} if self._only_provider else {}),
            "messages": [{"role": "user", "content": prompt}],
            "response_format": {"type": "json_schema", "json_schema": {"name": "verdict", "strict": True, "schema": json_schema(schema)}},
        }
        if self._reasoning is not None:
            body["reasoning"] = self._reasoning
        try:
            r = self._http.post(API, headers={"Authorization": f"Bearer {self._key}"}, json=body)
        except httpx.HTTPError as exc:
            raise JudgeError(f"OpenRouter request failed: {type(exc).__name__}", transient=True) from None
        data = r.json() if r.headers.get("content-type", "").startswith("application/json") else {}
        code = r.status_code if r.status_code != 200 else int((data.get("error") or {}).get("code") or 200)
        if code != 200:
            raise JudgeError(f"OpenRouter returned HTTP {code}", rate_limited=code == 429, transient=code >= 500)
        usage = data.get("usage") or {}
        self.tokens_in += usage.get("prompt_tokens", 0)
        self.tokens_out += usage.get("completion_tokens", 0)
        self.cost_usd += usage.get("cost", 0) or 0
        if usage.get("is_byok"):  # billed by the provider to the owner's key: invisible in `cost`
            self.byok_calls += 1
            self.cost_usd += (usage.get("cost_details") or {}).get("upstream_inference_cost", 0) or 0
        self._last_provider = data.get("provider") or ""
        if self._last_provider:
            self.providers.add(self._last_provider)
        choices = data.get("choices") or []
        text = ((choices[0].get("message") or {}).get("content") or "") if choices else ""
        try:
            value = json.loads(_strip_fences(text))
        except json.JSONDecodeError:
            raise JudgeError("OpenRouter reply was not valid JSON", transient=True) from None
        if not isinstance(value, dict):
            raise JudgeError("OpenRouter reply was not a JSON object")
        return value
