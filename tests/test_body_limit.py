"""/query and /feedback refuse a large body before the app reads or parses it."""

import asyncio
import json
from dataclasses import replace

from backend.app import MAX_JSON_BYTES
from backend.body_limit import BodyLimit
from tests.test_app import BASE, ORIGIN, _client

HUGE = json.dumps({"question": "x" * 20_000})


def _post(client, path, content, **headers):
    return client.post(path, content=content, headers={"Content-Type": "application/json", **headers})


def test_a_large_body_is_refused_and_costs_no_rate_limit_slot():
    client = _client(replace(BASE, per_ip_per_minute=1))
    refused = _post(client, "/query", HUGE, Origin=ORIGIN)
    assert refused.status_code == 413 and refused.json() == {"error": "too_large"}
    assert refused.headers["access-control-allow-origin"] == ORIGIN  # the browser can read the answer
    assert _post(client, "/query", json.dumps({"question": "How?"})).status_code == 200


def test_feedback_has_the_same_limit_and_the_lab_keeps_its_own():
    client = _client()
    assert _post(client, "/feedback", HUGE).status_code == 413
    upload = client.post("/lab/documents", files={"file": ("a.md", b"# Title\n\n" + b"word " * 20_000)})
    assert upload.status_code != 413


def test_the_largest_valid_question_still_passes():
    # 500 characters outside the Basic Multilingual Plane, each escaped as a 12-byte surrogate pair.
    body = json.dumps({"question": "\U0001f600" * BASE.max_question_chars, "project": "fastapi"})
    assert 6_000 < len(body) < MAX_JSON_BYTES
    assert _post(_client(), "/query", body).status_code == 200


def _drive(chunks, max_bytes, headers=()):
    """Run the middleware over a body sent in several messages with no Content-Length."""
    seen: list[bytes] = []
    sent: list[dict] = []
    reads = 0
    messages = [{"type": "http.request", "body": c, "more_body": i < len(chunks) - 1} for i, c in enumerate(chunks)]

    async def app(scope, receive, send):
        seen.append((await receive())["body"])

    async def receive():
        nonlocal reads
        reads += 1
        return messages.pop(0)

    async def send(message):
        sent.append(message)

    scope = {"type": "http", "method": "POST", "path": "/query", "headers": list(headers)}
    asyncio.run(BodyLimit(app, max_bytes, {"/query"})(scope, receive, send))
    return seen, sent, reads


def test_a_chunked_body_is_counted_as_it_arrives():
    seen, sent, reads = _drive([b"aaaa"] * 5, max_bytes=10)
    assert seen == [] and sent[0]["status"] == 413 and reads == 3  # stops at the first byte over


def test_a_chunked_body_within_the_limit_reaches_the_app_whole():
    seen, sent, _ = _drive([b"ab", b"cd"], max_bytes=10)
    assert seen == [b"abcd"] and sent == []


def test_a_declared_length_over_the_limit_is_refused_without_reading():
    seen, sent, reads = _drive([b"a"], max_bytes=10, headers=[(b"content-length", b"11")])
    assert seen == [] and sent[0]["status"] == 413 and reads == 0
