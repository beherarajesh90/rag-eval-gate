"""The generator behind a committed cache, so an unchanged pull request makes no calls.

The key covers everything sent to the model (the full message list, so the passages and the
system prompt) and the model parameters. A change to retrieval, `top_k` or the prompt is
therefore a miss. A miss with no live client, or past the call cap, raises: the item is
reported as not run and the gate fails closed.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable, Iterator
from typing import Any

from evals.judge.gemini import JudgeCache
from rag.llm import LLMClient, LLMError


class CachedGenerator:
    def __init__(
        self, live: LLMClient | None, params: dict[str, Any], cache: JudgeCache, max_calls: int,
        min_interval: float = 12.0, sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._live = live
        self._params = params
        self._cache = cache
        self._max_calls = max_calls
        self._min_interval = min_interval  # Groq free tier: 8,000 tokens a minute; a request is about 1,500
        self._sleep = sleep
        self.live_calls = 0
        self.cache_hits = 0

    def key(self, messages: list[dict[str, str]]) -> str:
        blob = json.dumps({"params": self._params, "messages": messages}, sort_keys=True)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def stream(self, messages: list[dict[str, str]]) -> Iterator[str]:
        key = self.key(messages)
        if (hit := self._cache.get(key)) is not None:
            self.cache_hits += 1
            yield hit["text"]
            return
        if self._live is None or self.live_calls >= self._max_calls:
            raise LLMError("answer not cached and no live call allowed (no key, or the call cap is reached)")
        if self.live_calls:
            self._sleep(self._min_interval)
        self.live_calls += 1
        text = "".join(self._live.stream(messages))
        if text.strip():
            self._cache.put(key, {"text": text})
        yield text
