"""What a request leaves behind for the operator: one log line and spans, never any text."""

import json
import logging
import re
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

import backend.observe as observe
from backend.app import create_app
from rag.llm import GroqClient, LLMError
from tests.test_app import BASE, FakeIndex, FakeLLM

QUESTION = "How do I enable SECRETWORD in CORS?"


class UsageLLM(FakeLLM):
    reports_usage = True

    def stream(self, messages, on_usage=None):
        yield from super().stream(messages)
        on_usage(1200, 85)


class BrokenLLM(FakeLLM):
    def stream(self, messages):
        raise LLMError("busy")
        yield


def _client(llm=None, settings=BASE):
    spans = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(spans))
    app = create_app(settings, FakeIndex(), llm or UsageLLM(), tracer_provider=provider)
    return TestClient(app), spans


def _lines(caplog):
    return [r.getMessage() for r in caplog.records if r.name == "backend.observe"]


def _fields(line):
    return dict(re.findall(r"(\w+)=(\S+)", line))


def test_each_question_leaves_one_line_with_timings_and_token_counts(caplog):
    client, _ = _client()
    with caplog.at_level(logging.INFO):
        r = client.post("/query", json={"question": QUESTION})
    (line,) = _lines(caplog)
    f = _fields(line)
    assert f["status"] == "ok" and f["request_id"] == r.headers["x-request-id"]
    assert f["prompt_tokens"] == "1200" and f["completion_tokens"] == "85" and int(f["hits"]) >= 1
    assert 0 <= int(f["retrieval_ms"]) <= int(f["first_token_ms"]) <= int(f["total_ms"])
    assert "SECRETWORD" not in caplog.text


def test_a_model_failure_is_recorded_as_such(caplog):
    client, _ = _client(BrokenLLM())
    with caplog.at_level(logging.INFO):
        client.post("/query", json={"question": QUESTION})
    (line,) = _lines(caplog)
    assert _fields(line)["status"] == "llm_error"


def test_a_refused_question_is_counted(caplog):
    from dataclasses import replace

    client, _ = _client(settings=replace(BASE, per_ip_per_minute=1))
    with caplog.at_level(logging.INFO):
        client.post("/query", json={"question": QUESTION})
        client.post("/query", json={"question": QUESTION})
    assert [_fields(x)["status"] for x in _lines(caplog)] == ["ok", "rate_limited"]


def test_spans_time_retrieval_and_generation_and_carry_no_text():
    client, spans = _client()
    r = client.post("/query", json={"question": QUESTION})
    by_name = {s.name: s for s in spans.get_finished_spans()}
    server = by_name["POST /query"]
    retrieve, generate = by_name["rag.retrieve"], by_name["rag.generate"]
    assert retrieve.context.trace_id == generate.context.trace_id == server.context.trace_id
    assert retrieve.parent.span_id == generate.parent.span_id == server.context.span_id
    assert retrieve.attributes["rag.retrieval.hits"] >= 1
    assert generate.attributes["gen_ai.usage.input_tokens"] == 1200
    assert generate.attributes["rag.request_id"] == r.headers["x-request-id"]
    assert retrieve.start_time <= retrieve.end_time <= generate.end_time
    everything = " ".join(f"{s.name} {dict(s.attributes)} {[e.attributes and dict(e.attributes) for e in s.events]}"
                          for s in spans.get_finished_spans())
    assert "SECRETWORD" not in everything and "middleware" not in everything.lower()


@pytest.mark.parametrize("call", [
    lambda c: c.post("/lab/documents/secret-session-id/chunks", json={}),
    lambda c: c.get("/health"),
    lambda c: c.get("/nothing-here/SECRETWORD"),
    lambda c: c.post("/query?token=SECRETWORD", json={"question": "hi"}),
])
def test_paths_that_could_identify_a_visitor_are_not_traced(call):
    client, spans = _client()
    call(client)
    assert [s for s in spans.get_finished_spans() if "http.request.method" in s.attributes] == []


def test_the_framework_does_not_export_exception_text():
    assert observe.telemetry(None)["logs"] is False


def test_the_groq_client_reports_token_usage_from_the_last_chunk():
    def chunk(content, usage=None, finish=None):
        return SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=content), finish_reason=finish)],
                               x_groq=SimpleNamespace(usage=usage) if usage else None)

    reply = [chunk("a"), chunk("b"), chunk(None, SimpleNamespace(prompt_tokens=7, completion_tokens=2), "stop")]
    create = lambda **kwargs: iter(reply)
    client = GroqClient("k", "m", client=SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create))))
    seen = []
    assert list(client.stream([], on_usage=lambda p, c: seen.append((p, c)))) == ["a", "b"]
    assert seen == [(7, 2)] and GroqClient.reports_usage
    assert list(client.stream([])) == ["a", "b"]


def test_a_sign_in_token_reaches_no_span():
    from tests.test_auth import token, verifier

    spans = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(spans))
    client = TestClient(create_app(BASE, FakeIndex(), UsageLLM(), tracer_provider=provider, verifier=verifier(),
                                   internal=FakeIndex()))
    good, bad = token(), token(aud="https://other.example")
    for t, expected in ((good, 200), (bad, 401)):
        r = client.post("/query", json={"question": QUESTION}, headers={"Authorization": f"Bearer {t}"})
        assert r.status_code == expected
    finished = spans.get_finished_spans()
    assert {"POST /query", "rag.generate"} <= {s.name for s in finished}  # the server span is really there
    exported = "".join(s.to_json() for s in finished)  # names, attributes, events, status, resource
    assert "staff" in exported
    for t in (good, bad):
        assert all(part not in exported for part in (t, *t.split(".")[1:]))


def _done(response):
    events = [json.loads(frame[6:]) for frame in response.text.split("\n\n") if frame.startswith("data: ")]
    (done,) = [e for e in events if e["type"] == "done"]
    return done


def test_the_answer_ends_with_what_it_cost():
    client, _ = _client()
    r = client.post("/query", json={"question": QUESTION})
    d = _done(r)["details"]
    assert d["request_id"] == r.headers["x-request-id"] and d["model"] == BASE.generator_model
    assert (d["prompt_tokens"], d["completion_tokens"]) == (1200, 85)
    assert d["passages"] >= 1 and d["retrieval"] == "bm25"
    assert 0 <= d["retrieval_ms"] <= d["first_token_ms"] <= d["total_ms"]
    assert "SECRETWORD" not in json.dumps(_done(r))


def test_unreported_token_counts_are_null_not_zero():
    client, _ = _client(FakeLLM())
    d = _done(client.post("/query", json={"question": QUESTION}))["details"]
    assert d["prompt_tokens"] is None and d["completion_tokens"] is None


def test_no_model_is_named_when_none_was_called():
    class Nothing(FakeIndex):
        def search(self, query, k, project=None):
            return []

    d = _done(TestClient(create_app(BASE, Nothing(), UsageLLM())).post("/query", json={"question": QUESTION}))["details"]
    assert d["passages"] == 0 and d["model"] is None
