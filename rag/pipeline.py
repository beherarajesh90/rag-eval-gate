"""RAG pipeline: retrieve, fit context, generate, and emit a stream of events.

Events, in order:
  {"type": "citations", "items": [{"n", "source", "anchor", "snippet", "url"}, ...]}
  {"type": "token", "text": str}            (zero or more)
  {"type": "cited", "ns": [int, ...]}       (passage numbers the answer actually cites)
  {"type": "done"}
On a model failure the stream ends with {"type": "error", "message": str} instead.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any, Protocol

from rag.generate import DOCS, PromptStyle, build_messages, extract_citations, fit_context
from rag.llm import LLMClient, LLMError
from rag.types import Hit

EMPTY_ANSWER_MESSAGE = "The model returned an empty answer. Please try again."
SNIPPET_CHARS = 200


class Retriever(Protocol):
    def search(self, query: str, k: int, project: str | None = None) -> list[Hit]: ...


def _citation_items(hits: list[Hit]) -> list[dict[str, Any]]:
    return [
        {
            "n": n,
            "source": h.chunk.source,
            "anchor": h.chunk.anchor,
            "snippet": h.chunk.text[:SNIPPET_CHARS],
            "url": h.chunk.url if h.chunk.url.startswith("http") else "",  # an upload has no page
        }
        for n, h in enumerate(hits, start=1)
    ]


def answer_stream(
    question: str, project: str | None, index: Retriever, llm: LLMClient, k: int, style: PromptStyle = DOCS
) -> Iterator[dict[str, Any]]:
    # Only passages that fit the context budget are numbered, shown, and sent to the model.
    hits = fit_context(index.search(question, k, project))
    yield {"type": "citations", "items": _citation_items(hits)}

    if not hits:
        yield {"type": "token", "text": style.abstain}
        yield {"type": "cited", "ns": []}
        yield {"type": "done"}
        return

    parts: list[str] = []
    try:
        for delta in llm.stream(build_messages(question, hits, style)):
            parts.append(delta)
            yield {"type": "token", "text": delta}
    except LLMError as exc:
        yield {"type": "error", "message": str(exc)}
        return

    answer = "".join(parts)
    if not answer.strip():
        yield {"type": "error", "message": EMPTY_ANSWER_MESSAGE}
        return
    yield {"type": "cited", "ns": extract_citations(answer, len(hits))}
    yield {"type": "done"}
