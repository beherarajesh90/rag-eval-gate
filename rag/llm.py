"""LLM client abstraction and the Groq implementation."""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterator
from typing import Any, Protocol

log = logging.getLogger(__name__)

RATE_LIMITED_MESSAGE = "The demo's free model quota is busy right now. Please try again in a minute."
UNAVAILABLE_MESSAGE = "The language model is unavailable right now. Please try again shortly."


class LLMError(Exception):
    """Provider failure with a message that is safe to show to users (never contains secrets)."""


class LLMClient(Protocol):
    def stream(self, messages: list[dict[str, str]]) -> Iterator[str]: ...


def generation_params(
    model: str, max_completion_tokens: int = 1024, reasoning_effort: str = "low", temperature: float = 0
) -> dict[str, Any]:
    """Everything but the messages that shapes a reply. The client sends it and the smoke gate's
    cache is keyed on it, so a change here is a cache miss rather than a stale replay."""
    return {"model": model, "temperature": temperature, "reasoning_effort": reasoning_effort,
            "include_reasoning": False, "max_completion_tokens": max_completion_tokens}


class GroqClient:
    """Streams answer text from Groq.

    gpt-oss models reason before answering. Reasoning runs at low effort and is excluded
    from the response (`include_reasoning=False`); only `delta.content` is yielded, so
    reasoning text can never reach users. `max_completion_tokens` (not the deprecated
    `max_tokens`) leaves room for reasoning plus the answer.
    """

    reports_usage = True  # `stream` takes `on_usage`

    def __init__(
        self,
        api_key: str,
        model: str,
        client: Any | None = None,
        max_completion_tokens: int = 1024,
        reasoning_effort: str = "low",
        temperature: float = 0,
    ) -> None:
        if client is None:
            import groq

            # No SDK retries: on the free tier a hidden retry burns quota and delays the
            # friendly error. Short timeout so a stuck call fails fast.
            client = groq.Groq(api_key=api_key, max_retries=0, timeout=30.0)
        self._client = client
        self._params = generation_params(model, max_completion_tokens, reasoning_effort, temperature)

    def stream(self, messages: list[dict[str, str]],
               on_usage: Callable[[int, int], None] | None = None) -> Iterator[str]:
        """Yield the answer text. `on_usage(prompt_tokens, completion_tokens)` is called if the
        provider reports them, which Groq does on the last chunk of a stream."""
        response = None
        try:
            response = self._client.chat.completions.create(messages=messages, stream=True, **self._params)
            for chunk in response:
                usage = getattr(getattr(chunk, "x_groq", None), "usage", None)
                if usage is not None and on_usage is not None:
                    on_usage(usage.prompt_tokens, usage.completion_tokens)
                if not chunk.choices:
                    continue
                choice = chunk.choices[0]
                content = getattr(choice.delta, "content", None)
                if content:
                    yield content
                finish = getattr(choice, "finish_reason", None)
                if finish == "length":
                    # Reasoning plus answer hit max_completion_tokens: the answer is cut off.
                    log.warning("LLM answer truncated: finish_reason=length (max_completion_tokens=%d)",
                                self._params["max_completion_tokens"])
        except LLMError:
            raise
        except Exception as exc:  # provider SDK errors, network errors
            log.warning("LLM call failed: %s status=%s", type(exc).__name__, getattr(exc, "status_code", None))
            raise LLMError(_safe_message(exc)) from None
        finally:
            # Stop upstream generation (and quota use) if the client went away mid-answer.
            close = getattr(response, "close", None)
            if callable(close):
                close()


def _safe_message(exc: Exception) -> str:
    status = getattr(exc, "status_code", None)
    if status == 429 or type(exc).__name__ == "RateLimitError":
        return RATE_LIMITED_MESSAGE
    return UNAVAILABLE_MESSAGE
