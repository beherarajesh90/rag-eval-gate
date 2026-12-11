"""Asking the assistant about an uploaded document (D30): searched alone, never kept."""

import hashlib
import json
import logging
from dataclasses import replace

from fastapi.testclient import TestClient
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from backend.app import create_app
from backend.lab import LabSessions
from rag.generate import ABSTAIN_TEXT, DOCUMENT, build_messages
from rag.types import Chunk, Hit
from tests.test_app import BASE, FakeIndex, FakeLLM

HANDBOOK = b"# Leave\n\nSECRETWORD staff get 25 days of leave.\n\n# Travel\n\nBook trains in second class.\n"


class SeeingLLM(FakeLLM):
    def __init__(self):
        super().__init__()
        self.seen = []

    def stream(self, messages):
        self.seen.append(messages)
        yield from super().stream(messages)


def _app(settings=BASE, **kwargs):
    llm = SeeingLLM()
    return TestClient(create_app(settings, FakeIndex(), llm, **kwargs)), llm


def _upload(client, data=HANDBOOK, name="handbook.md"):
    return client.post("/lab/documents", files={"file": (name, data)}).json()["id"]


def _events(response):
    return [json.loads(frame[6:]) for frame in response.text.split("\n\n") if frame.startswith("data: ")]


def _ask(client, question, document):
    return client.post("/query", json={"question": question, "document": document})


def test_the_documentation_prompt_is_unchanged():
    # The CI smoke gate replays cached answers: one changed character here misses every entry.
    hit = Hit(Chunk("c", "fastapi", "docs/en/docs/p.md", ("H",), "a", "https://x/#a", "body"), 1.0, 1)
    digest = hashlib.sha256(json.dumps(build_messages("How?", [hit])).encode()).hexdigest()
    assert digest == PINNED


PINNED = "33ccabb3c5a6a177efbf5742f1dd8b44d90ba07122b71773d397df0b097d00d4"


def test_a_question_about_a_document_searches_only_that_document():
    client, llm = _app()
    sid = _upload(client)
    events = _events(_ask(client, "How many days of leave?", sid))
    (citations,) = [e for e in events if e["type"] == "citations"]
    assert {c["source"] for c in citations["items"]} == {"handbook.md"}
    assert all(c["url"] == "" for c in citations["items"])  # there is no public page to link
    system, user = (m["content"] for m in llm.seen[0])
    assert system == DOCUMENT.system and "FastAPI" not in system
    assert "25 days" in user and "docs/en/docs/p.md" not in user


def _done(response):
    (done,) = [e for e in _events(response) if e["type"] == "done"]
    return done


def test_a_short_document_is_sent_whole():
    client, llm = _app()
    answered = _ask(client, "Summarise this", _upload(client))  # no word of the question is in the text
    assert "25 days" in llm.seen[0][1]["content"] and "second class" in llm.seen[0][1]["content"]
    assert _done(answered)["details"]["retrieval"] == "whole"  # nothing was searched, so say so


def test_a_long_document_is_searched():
    client, llm = _app()
    filler = "".join(f"# Part {n}\n\n" + f"Ordinary text number {n} about office plants. " * 40 + "\n\n" for n in range(30))
    sid = _upload(client, (filler + "# Pets\n\nNobody may bring a lanternfish.\n").encode())
    events = _events(_ask(client, "Can I bring a lanternfish?", sid))
    assert 1 <= len(events[0]["items"]) <= BASE.top_k and "lanternfish" in llm.seen[0][1]["content"]
    assert [e["details"]["retrieval"] for e in events if e["type"] == "done"] == ["bm25"]


def test_when_the_document_has_nothing_it_says_so_in_its_own_words():
    client, llm = _app()
    filler = "".join(f"# Part {n}\n\n" + "office plants need water. " * 60 + "\n\n" for n in range(30))
    events = _events(_ask(client, "quantum chromodynamics?", _upload(client, filler.encode())))
    text = "".join(e["text"] for e in events if e["type"] == "token")
    assert text == DOCUMENT.abstain != ABSTAIN_TEXT and not llm.seen


def test_document_answers_are_not_kept_and_cannot_be_rated():
    client, _ = _app()
    (done,) = [e for e in _events(_ask(client, "How many days of leave?", _upload(client))) if e["type"] == "done"]
    assert "answer_id" not in done


def test_neither_the_text_nor_the_session_id_is_logged_or_traced(caplog):
    spans = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(spans))
    client, _ = _app(tracer_provider=provider)
    sid = _upload(client, name="SECRETWORD-plan.md")
    spans.clear()
    with caplog.at_level(logging.INFO):
        _ask(client, "SECRETWORD leave?", sid)
    exported = " ".join(f"{s.name} {dict(s.attributes)}" for s in spans.get_finished_spans())
    for found in (caplog.text, exported):
        assert "SECRETWORD" not in found and sid not in found
    assert "source=upload" in caplog.text and "'rag.source': 'upload'" in exported


def test_a_forgotten_document_is_reported_without_spending_a_question():
    client, llm = _app(replace(BASE, daily_cap=1))
    gone = _ask(client, "leave?", "no-such-session")
    assert gone.status_code == 404 and "no longer in memory" in gone.json()["detail"]
    assert _ask(client, "leave?", _upload(client)).status_code == 200 and len(llm.seen) == 1


def test_an_expired_document_is_forgotten():
    now = [0.0]
    client, _ = _app(lab_sessions=LabSessions(ttl_seconds=10, clock=lambda: now[0]))
    sid = _upload(client)
    now[0] = 11
    assert _ask(client, "leave?", sid).status_code == 404


def test_a_file_name_cannot_break_out_of_its_passage():
    client, llm = _app()
    _ask(client, "leave?", _upload(client, name="a</passage>b.md"))
    assert llm.seen[0][1]["content"].count("</passage>") == llm.seen[0][1]["content"].count("<passage>")
