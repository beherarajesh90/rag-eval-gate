"""LLM client abstraction and the Groq implementation."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any, Protocol

RATE_LIMITED_MESSAGE = "The demo's free model quota is busy right now. Please try again in a minute."
UNAVAILABLE_MESSAGE = "The language model is unavailable right now. Please try again shortly."


class LLMError(Exception):
    """Provider failure with a message that is safe to show to users (never contains secrets)."""


class LLMClient(Protocol):
    def stream(self, messages: list[dict[str, str]]) -> Iterator[str]: ...


class GroqClient:
    """Streams answer text from Groq.

    gpt-oss models reason before answering. Reasoning runs at low effort and is excluded
    from the response (`include_reasoning=False`); only `delta.content` is yielded, so
    reasoning text can never reach users. `max_completion_tokens` (not the deprecated
    `max_tokens`) leaves room for reasoning plus the answer.
    """

    def __init__(
        self,
        api_key: str,
        model: str,
        client: Any | None = None,
        max_completion_tokens: int = 1024,
        reasoning_effort: str = "low",
    ) -> None:
        if client is None:
            import groq

            client = groq.Groq(api_key=api_key)
        self._client = client
        self._model = model
        self._max_completion_tokens = max_completion_tokens
        self._reasoning_effort = reasoning_effort

    def stream(self, messages: list[dict[str, str]]) -> Iterator[str]:
        try:
            response = self._client.chat.completions.create(
                model=self._model,
                messages=messages,
                stream=True,
                temperature=0,
                reasoning_effort=self._reasoning_effort,
                include_reasoning=False,
                max_completion_tokens=self._max_completion_tokens,
            )
            for chunk in response:
                if not chunk.choices:
                    continue
                content = getattr(chunk.choices[0].delta, "content", None)
                if content:
                    yield content
        except LLMError:
            raise
        except Exception as exc:  # provider SDK errors, network errors
            raise LLMError(_safe_message(exc)) from None


def _safe_message(exc: Exception) -> str:
    status = getattr(exc, "status_code", None)
    if status == 429 or type(exc).__name__ == "RateLimitError":
        return RATE_LIMITED_MESSAGE
    return UNAVAILABLE_MESSAGE
