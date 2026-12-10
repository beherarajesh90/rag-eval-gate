"""Gemini over REST for the judge (P2b).

The key goes in the `x-goog-api-key` header, never the URL, and never into an error message.
Calls are paced (the Flash-Lite free tier allows 15 a minute and 500 a day, D20), capped per
run, and cached by a hash of everything that shapes the reply, so a rerun costs nothing and a
failed call is never remembered. Reasoning is not requested; the schema puts the evidence
fields before each verdict so the model writes its working first.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol

import httpx

API = "https://generativelanguage.googleapis.com/v1beta/models"


class JudgeError(Exception):
    """A failed judge call, with a message that is safe to print (no key, no document text)."""

    def __init__(self, message: str, rate_limited: bool = False, transient: bool = False) -> None:
        super().__init__(message)
        self.rate_limited = rate_limited
        self.transient = transient  # worth another try: server error, timeout, unparseable reply


class BudgetExceeded(Exception):
    """The run's cap on live calls was reached; stop cleanly and resume later."""


class ServiceUnavailable(BudgetExceeded):
    """Several calls in a row failed despite retries. Carrying on would spend the cap on an outage.

    A subclass of BudgetExceeded, so every runner stops the same clean way."""


class JudgeClient(Protocol):
    def generate_json(self, prompt: str, schema: dict[str, Any]) -> dict[str, Any]: ...


def _strip_fences(text: str) -> str:
    """Gemma 4 sometimes wraps the JSON in a ```json opener or leaves a stray closing ``` line."""
    text = text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1] if "\n" in text else ""
    if text.endswith("```"):
        text = text[:-3]
    return text.strip()


class JudgeCache:
    """Append-only JSON lines keyed by request hash. Only successful replies are stored."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._data: dict[str, dict[str, Any]] = {}
        self.skipped = 0  # unreadable lines (two processes appending at once); their items are simply asked again
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    try:
                        row = json.loads(line)
                        self._data[row["key"]] = row["value"]
                    except (json.JSONDecodeError, KeyError, TypeError):
                        self.skipped += 1

    def get(self, key: str) -> dict[str, Any] | None:
        return self._data.get(key)

    def put(self, key: str, value: dict[str, Any], **extra: str) -> None:
        self._data[key] = value
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps({"key": key, "value": value, **extra}, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())


class GeminiClient:
    def __init__(
        self,
        api_key: str,
        model: str,
        http: httpx.Client | None = None,
        cache: JudgeCache | None = None,
        min_interval: float = 4.5,
        max_calls: int | None = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
        retries: int = 0,
        stop_after_failures: int = 5,
    ) -> None:
        self._key = api_key
        self.model = model
        self._http = http or httpx.Client(timeout=60.0)
        self._cache = cache
        self._min_interval = min_interval
        self._max_calls = max_calls
        self._sleep = sleep
        self._clock = clock
        self._retries = retries
        self._stop_after_failures = stop_after_failures
        self._failed_in_row = 0  # calls that used up their retries since the server last answered
        self._last_failure = ""
        self._last_call: float | None = None
        self.live_calls = 0  # logical calls that missed the cache
        self.attempts = 0  # HTTP requests sent, retries included; this is what the cap limits
        self.retried = 0
        self.cache_hits = 0
        self.tokens_in = 0
        self.tokens_out = 0

    def _cache_key(self, prompt: str, schema: dict[str, Any]) -> str:
        blob = json.dumps({"model": self.model, "prompt": prompt, "schema": schema, "temperature": 0}, sort_keys=True)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def generate_json(self, prompt: str, schema: dict[str, Any]) -> dict[str, Any]:
        key = self._cache_key(prompt, schema)
        if self._cache and (hit := self._cache.get(key)) is not None:
            self.cache_hits += 1
            return hit
        self._check_service()
        self._check_cap()
        if self._last_call is not None:
            wait = self._min_interval - (self._clock() - self._last_call)
            if wait > 0:
                self._sleep(wait)
        self._last_call = self._clock()
        self.live_calls += 1
        try:
            value = self._call_with_retries(prompt, schema)
        except JudgeError as exc:
            self._failed_in_row = self._failed_in_row + 1 if exc.transient else 0
            self._last_failure = str(exc)
            self._check_service()
            raise
        self._failed_in_row = 0
        if self._cache:
            self._cache.put(key, value, **self._cache_extra())
        return value

    def _cache_extra(self) -> dict[str, str]:
        """Extra fields stored beside a cached reply (nothing for Gemini)."""
        return {}

    def _check_service(self) -> None:
        if self._failed_in_row >= self._stop_after_failures:
            raise ServiceUnavailable(f"{self._failed_in_row} calls in a row failed, last: {self._last_failure}")

    def _check_cap(self) -> None:
        if self._max_calls is not None and self.attempts >= self._max_calls:
            raise BudgetExceeded(f"call cap of {self._max_calls} reached")

    def _call_with_retries(self, prompt: str, schema: dict[str, Any]) -> dict[str, Any]:
        """Retry a transient failure (server error, timeout, unparseable reply) with 5s, 10s, 20s... pauses.

        A rate limit (429) is never retried: it means stop, not try again. Every attempt counts
        against the run's cap, so retries cannot push a run past the limit it was given."""
        for attempt in range(self._retries + 1):
            if attempt:
                self._check_cap()
            self.attempts += 1
            try:
                return self._call(prompt, schema)
            except JudgeError as exc:
                if exc.rate_limited or not exc.transient or attempt == self._retries:
                    raise
                self.retried += 1
                self._sleep(5.0 * 2**attempt)
        raise AssertionError("unreachable")  # pragma: no cover

    def _call(self, prompt: str, schema: dict[str, Any]) -> dict[str, Any]:
        body = {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0, "responseMimeType": "application/json", "responseSchema": schema},
        }
        try:
            r = self._http.post(f"{API}/{self.model}:generateContent", headers={"x-goog-api-key": self._key}, json=body)
        except httpx.HTTPError as exc:
            raise JudgeError(f"Gemini request failed: {type(exc).__name__}", transient=True) from None
        if r.status_code != 200:
            raise JudgeError(f"Gemini returned HTTP {r.status_code}", rate_limited=r.status_code == 429,
                             transient=r.status_code >= 500)
        data = r.json()
        usage = data.get("usageMetadata", {})
        self.tokens_in += usage.get("promptTokenCount", 0)
        self.tokens_out += usage.get("candidatesTokenCount", 0)
        candidates = data.get("candidates") or []
        if not candidates:
            reason = data.get("promptFeedback", {}).get("blockReason", "unknown")
            raise JudgeError(f"Gemini returned no candidates (blocked: {reason})")
        parts = candidates[0].get("content", {}).get("parts") or []
        text = "".join(p.get("text", "") for p in parts)
        try:
            value = json.loads(_strip_fences(text))
        except json.JSONDecodeError:
            raise JudgeError("Gemini reply was not valid JSON", transient=True) from None
        if not isinstance(value, dict):
            raise JudgeError("Gemini reply was not a JSON object")
        return value
