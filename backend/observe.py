"""What a request leaves behind for the operator: one log line per question, and spans.

Only numbers and fixed words are recorded. A question, an answer, a passage, a link or a
visitor's address never goes into a log line or a span.

HTTP spans and metrics come from FastAPI's own OpenTelemetry support. Nothing is exported
until the operator sets `FASTAPI_OTEL_AUTO_CONFIGURE=true` and the standard
`OTEL_EXPORTER_OTLP_*` variables. Two of its defaults are changed here:
- its log records carry exception messages, which can repeat a question or a key, so they are off;
- it records the request path, which in the Lab holds the session id that guards a document, so
  only the fixed paths below are traced.

On top of that, each question gets two child spans, `rag.retrieve` and `rag.generate`, with
the token usage the model provider reports.
"""

from __future__ import annotations

import logging
import time
import uuid
from collections.abc import Iterator
from typing import Any

from opentelemetry import context, trace
from opentelemetry.trace import Status, StatusCode

log = logging.getLogger(__name__)

TRACED_PATHS = frozenset({"/query", "/feedback", "/lab/documents", "/lab/documents/url"})


def _untraced(scope: Any) -> bool:
    return scope.get("path") not in TRACED_PATHS or bool(scope.get("query_string"))


def telemetry(tracer_provider: Any) -> dict[str, Any]:
    """Settings for `FastAPI(telemetry=...)`."""
    return {"tracer_provider": tracer_provider, "logs": False, "operation_spans": False, "exclude": _untraced}


def tracer(tracer_provider: Any = None) -> Any:
    return trace.get_tracer("rag-eval-gate", tracer_provider=tracer_provider)


def rejected(status: str) -> None:
    """A question refused before any work was done."""
    log.info("query status=%s", status)


class QueryRecord:
    """The timings and counts of one question, written out once when its stream ends."""

    def __init__(self, tracer: Any, model: str, retrieval: str, access: str = "public", source: str = "docs") -> None:
        self.request_id = uuid.uuid4().hex
        self.status = "cancelled"  # what stays if the visitor leaves before the stream ends
        self._tracer, self._model, self._retrieval, self._access = tracer, model, retrieval, access
        self._source = source  # "docs" or "upload": which was searched, never which document
        self._context = context.get_current()  # captured here: the stream runs on other threads
        self._start = time.time_ns()
        self._retrieved: int | None = None
        self._first_token: int | None = None
        self._hits = self._cited = self._chars = 0
        self._usage: tuple[int, int] | None = None
        self._done = False

    def usage(self, prompt_tokens: int, completion_tokens: int) -> None:
        self._usage = (prompt_tokens, completion_tokens)

    def seen(self, event: dict[str, Any]) -> None:
        """Take what is needed from one event of the answer stream."""
        kind = event["type"]
        if kind == "citations":
            self._retrieved, self._hits = time.time_ns(), len(event["items"])
        elif kind == "token":
            self._first_token = self._first_token or time.time_ns()
            self._chars += len(event["text"])
        elif kind == "cited":
            self._cited = len(event["ns"])
        elif kind == "done":
            self.status = "ok"
        elif kind == "error":
            self.status = "llm_error"

    def details(self) -> dict[str, Any]:
        """What the caller is told about their own answer. `total_ms` is taken here, as the answer ends."""
        prompt, completion = self._usage or (None, None)
        return {"request_id": self.request_id, "model": self._model if self._hits else None, "retrieval": self._retrieval,
                "passages": self._hits, "retrieval_ms": self._ms(self._retrieved), "first_token_ms": self._ms(self._first_token),
                "total_ms": self._ms(time.time_ns()), "prompt_tokens": prompt, "completion_tokens": completion}

    def _ms(self, at: int | None) -> int | None:
        return None if at is None else (at - self._start) // 1_000_000

    def finish(self) -> None:
        if self._done:
            return
        self._done = True
        end = time.time_ns()

        def ms(at: int | None) -> str:
            return "-" if at is None else str(self._ms(at))

        prompt, completion = self._usage or ("-", "-")
        log.info("query status=%s request_id=%s access=%s source=%s retrieval=%s hits=%d cited=%d answer_chars=%d retrieval_ms=%s "
                 "first_token_ms=%s total_ms=%s prompt_tokens=%s completion_tokens=%s", self.status, self.request_id,
                 self._access, self._source, self._retrieval, self._hits, self._cited, self._chars, ms(self._retrieved), ms(self._first_token),
                 ms(end), prompt, completion)
        common = {"rag.request_id": self.request_id, "rag.status": self.status, "rag.access": self._access,
                  "rag.source": self._source}
        self._span("rag.retrieve", self._start, self._retrieved or end, self._retrieved is None,
                   {**common, "rag.retrieval.mode": self._retrieval, "rag.retrieval.hits": self._hits})
        if self._retrieved is None or not self._hits:  # no passages: the model is not called
            return
        attributes = {**common, "gen_ai.operation.name": "chat", "gen_ai.system": "groq",
                      "gen_ai.request.model": self._model, "rag.answer.chars": self._chars,
                      "rag.answer.citations": self._cited}
        if self._usage:
            attributes["gen_ai.usage.input_tokens"], attributes["gen_ai.usage.output_tokens"] = self._usage
        self._span("rag.generate", self._retrieved, end, self.status != "ok", attributes)

    def _span(self, name: str, start: int, end: int, failed: bool, attributes: dict[str, Any]) -> None:
        span = self._tracer.start_span(name, context=self._context, start_time=start, attributes=attributes)
        if failed:
            span.set_status(Status(StatusCode.ERROR))
        span.end(end_time=end)


class Metered:
    """The model client, with its token usage sent to one question's record."""

    def __init__(self, llm: Any, record: QueryRecord) -> None:
        self._llm, self._record = llm, record

    def stream(self, messages: list[dict[str, str]]) -> Iterator[str]:
        if getattr(self._llm, "reports_usage", False):
            return self._llm.stream(messages, on_usage=self._record.usage)
        return self._llm.stream(messages)
