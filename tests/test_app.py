import json
import os
import subprocess
import sys
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

from fastapi.testclient import TestClient

from starlette.requests import Request

from backend.app import client_key, create_app
from rag.config import Settings
from rag.llm import LLMError
from rag.types import Chunk, Hit

ORIGIN = "https://demo.vercel.app"
BASE = Settings(groq_api_key="k", allowed_origin=ORIGIN, per_ip_per_minute=100, daily_cap=100)


class FakeIndex:
    def __len__(self) -> int:
        return 7

    def search(self, query: str, k: int, project: str | None = None) -> list[Hit]:
        c = Chunk("c0", "fastapi", "docs/en/docs/p.md", ("H",), "a", "https://x/p/#a", "body")
        return [Hit(c, 1.0, 1)]


class FakeLLM:
    def __init__(self, deltas=("Use X ", "[1]."), fail: bool = False):
        self.deltas = deltas
        self.fail = fail

    def stream(self, messages) -> Iterator[str]:
        yield self.deltas[0]
        if self.fail:
            raise LLMError("The language model is unavailable right now.")
        yield from self.deltas[1:]


def _client(settings: Settings = BASE, llm=None) -> TestClient:
    return TestClient(create_app(settings, FakeIndex(), llm or FakeLLM()))


def _events(resp) -> list[dict]:
    return [json.loads(line[len("data: ") :]) for line in resp.text.split("\n") if line.startswith("data: ")]


def test_health_reports_chunk_count():
    resp = _client().get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok", "chunks": 7}


def test_query_streams_sse_events_in_order():
    resp = _client().post("/query", json={"question": "How?"})
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/event-stream")
    assert [e["type"] for e in _events(resp)] == ["citations", "token", "token", "cited", "done"]


def test_stream_response_disables_buffering_headers():
    resp = _client().post("/query", json={"question": "How?"})
    assert resp.headers["cache-control"] == "no-cache"
    assert resp.headers["x-accel-buffering"] == "no"


def test_query_rejects_empty_whitespace_and_oversize_question_with_422():
    client = _client()
    assert client.post("/query", json={"question": ""}).status_code == 422
    assert client.post("/query", json={"question": "   \n "}).status_code == 422
    assert client.post("/query", json={"question": "x" * 501}).status_code == 422
    assert client.post("/query", json={}).status_code == 422
    assert client.post("/query", json={"question": "ok", "project": "django"}).status_code == 422


def test_query_per_ip_limit_returns_429_rate_limited_with_retry_after():
    client = _client(replace(BASE, per_ip_per_minute=2))
    assert client.post("/query", json={"question": "a"}).status_code == 200
    assert client.post("/query", json={"question": "a"}).status_code == 200
    resp = client.post("/query", json={"question": "a"})
    assert resp.status_code == 429
    assert resp.json() == {"error": "rate_limited"}
    assert resp.headers["retry-after"] == "60"


def test_per_ip_key_uses_rightmost_forwarded_for_value():
    client = _client(replace(BASE, per_ip_per_minute=1))
    h1 = {"X-Forwarded-For": "1.1.1.1, 2.2.2.2"}
    h2 = {"X-Forwarded-For": "9.9.9.9, 2.2.2.2"}  # spoofed left value, same proxy-added client
    assert client.post("/query", json={"question": "a"}, headers=h1).status_code == 200
    assert client.post("/query", json={"question": "a"}, headers=h2).status_code == 429


def test_query_daily_cap_returns_429_quota_reached():
    client = _client(replace(BASE, daily_cap=1))
    assert client.post("/query", json={"question": "a"}, headers={"X-Forwarded-For": "1.1.1.1"}).status_code == 200
    resp = client.post("/query", json={"question": "a"}, headers={"X-Forwarded-For": "3.3.3.3"})
    assert resp.status_code == 429
    assert resp.json() == {"error": "quota_reached"}


def test_invalid_requests_do_not_consume_quota():
    client = _client(replace(BASE, daily_cap=1))
    assert client.post("/query", json={"question": ""}).status_code == 422
    assert client.post("/query", json={"question": "a"}).status_code == 200


def test_cors_only_allows_configured_origin():
    client = _client()
    pre = {"Access-Control-Request-Method": "POST", "Access-Control-Request-Headers": "content-type"}
    ok = client.options("/query", headers={"Origin": ORIGIN, **pre})
    assert ok.headers.get("access-control-allow-origin") == ORIGIN
    bad = client.options("/query", headers={"Origin": "https://evil.example", **pre})
    assert "access-control-allow-origin" not in bad.headers


def test_cors_allows_each_origin_in_a_list_with_trailing_slash():
    client = _client(replace(BASE, allowed_origin="https://a.vercel.app/, http://localhost:3000"))
    pre = {"Access-Control-Request-Method": "POST", "Access-Control-Request-Headers": "content-type"}
    for origin in ("https://a.vercel.app", "http://localhost:3000"):
        resp = client.options("/query", headers={"Origin": origin, **pre})
        assert resp.headers.get("access-control-allow-origin") == origin


def test_root_returns_short_json_description():
    resp = _client().get("/")
    assert resp.status_code == 200
    assert resp.json()["service"] == "rag-eval-gate"


def test_llm_error_arrives_as_error_event_with_200_stream():
    resp = _client(llm=FakeLLM(fail=True)).post("/query", json={"question": "How?"})
    assert resp.status_code == 200
    events = _events(resp)
    assert [e["type"] for e in events] == ["citations", "token", "error"]
    assert "unavailable" in events[-1]["message"]


def test_unexpected_exception_becomes_generic_error_event():
    class BrokenLLM:
        def stream(self, messages):
            raise RuntimeError("secret internals")
            yield  # pragma: no cover

    resp = _client(llm=BrokenLLM()).post("/query", json={"question": "How?"})
    events = _events(resp)
    assert events[-1]["type"] == "error"
    assert "secret internals" not in resp.text


def test_importing_backend_app_needs_no_env_or_index(tmp_path: Path):
    env = {k: os.environ[k] for k in ("SYSTEMROOT", "PATH") if k in os.environ}
    root = Path(__file__).resolve().parents[1]
    env["PYTHONPATH"] = str(root)
    result = subprocess.run(
        [sys.executable, "-c", "import backend.app"], cwd=tmp_path, env=env, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr


def _request(headers: dict[str, str]) -> Request:
    raw = [(k.encode(), v.encode()) for k, v in headers.items()]
    return Request({"type": "http", "headers": raw, "client": ("127.0.0.1", 1)})


def test_client_key_skips_trusted_proxy_hops_and_ignores_spoofed_entries():
    # Chain measured on Render: [client-supplied..., real client, edge proxy, internal proxy].
    real = _request({"x-forwarded-for": "198.51.100.7, 104.16.0.1, 10.0.0.5"})
    spoofed = _request({"x-forwarded-for": "203.0.113.9, 198.51.100.7, 104.16.0.1, 10.0.0.5"})
    assert client_key(real, trusted_proxy_hops=2) == "198.51.100.7"
    assert client_key(spoofed, trusted_proxy_hops=2) == "198.51.100.7"


def test_client_key_with_short_chain_uses_rightmost_entry_not_client_controlled_left():
    req = _request({"x-forwarded-for": "6.6.6.6, 10.0.0.5"})
    assert client_key(req, trusted_proxy_hops=2) == "10.0.0.5"


def test_client_key_joins_duplicate_forwarded_for_header_lines():
    # A client-sent extra header line must not replace the chain the proxies appended to.
    raw = [(b"x-forwarded-for", b"6.6.6.6"), (b"x-forwarded-for", b"1.2.3.4, 198.51.100.7, 104.16.0.1, 10.0.0.5")]
    req = Request({"type": "http", "headers": raw, "client": ("127.0.0.1", 1)})
    assert client_key(req, trusted_proxy_hops=2) == "198.51.100.7"


def test_per_client_daily_limit_stops_one_client_draining_the_global_cap():
    s = replace(BASE, per_ip_per_minute=100, per_ip_per_day=2, daily_cap=100)
    c = _client(s)
    a = {"X-Forwarded-For": "198.51.100.7"}
    b = {"X-Forwarded-For": "198.51.100.8"}
    assert c.post("/query", json={"question": "q"}, headers=a).status_code == 200
    assert c.post("/query", json={"question": "q"}, headers=a).status_code == 200
    third = c.post("/query", json={"question": "q"}, headers=a)
    assert third.status_code == 429 and third.json() == {"error": "quota_reached"}
    assert c.post("/query", json={"question": "q"}, headers=b).status_code == 200


def test_per_ip_limit_separates_clients_behind_the_same_proxies():
    s = replace(BASE, trusted_proxy_hops=2, per_ip_per_minute=1, daily_cap=100)
    c = _client(s)
    a = {"X-Forwarded-For": "198.51.100.7, 104.16.0.1, 10.0.0.5"}
    b = {"X-Forwarded-For": "198.51.100.8, 104.16.0.1, 10.0.0.5"}
    assert c.post("/query", json={"question": "q"}, headers=a).status_code == 200
    assert c.post("/query", json={"question": "q"}, headers=b).status_code == 200
    assert c.post("/query", json={"question": "q"}, headers=a).status_code == 429


class StatusIndex(FakeIndex):
    def status(self) -> dict:
        return {"retrieval": "bm25", "dense": "loading", "reason": "embedding model loading"}


def test_health_reports_retrieval_status():
    client = TestClient(create_app(BASE, StatusIndex(), FakeLLM()))
    assert client.get("/health").json() == {
        "status": "ok",
        "chunks": 7,
        "retrieval": "bm25",
        "dense": "loading",
        "reason": "embedding model loading",
    }


def _serving_env(tmp_path, monkeypatch, retrieval: str):
    """Env for build_app with a tiny BM25 index and matching fake dense vectors."""
    import numpy as np

    from rag.bm25 import BM25Index
    from rag.build_vectors import write_vectors
    from rag.embed import DIM, MODEL_NAME

    chunks = [Chunk(f"c{i}", "fastapi", f"s{i}.md", ("H",), "h", "u", f"text number {i}") for i in range(3)]
    BM25Index.build(chunks).save(tmp_path / "bm25")
    rows = np.eye(3, DIM, dtype=np.float32)
    write_vectors(tmp_path / "dense", rows, chunks, MODEL_NAME, "0.9.1")
    if retrieval != "bm25":  # the server reads dense vectors from Qdrant only (P1e part 3)
        from rag.config import Settings
        from rag.qdrant_store import QdrantIndex, open_client

        client = open_client(Settings(qdrant_path=str(tmp_path / "q")))
        QdrantIndex.build(client, chunks, rows)
        client.close()
        monkeypatch.setenv("QDRANT_PATH", str(tmp_path / "q"))
    for name, value in {
        "GROQ_API_KEY": "test-key",
        "INDEX_DIR": str(tmp_path / "bm25"),
        "DENSE_DIR": str(tmp_path / "dense"),
        "RETRIEVAL": retrieval,
        "ALLOWED_ORIGIN": ORIGIN,
    }.items():
        monkeypatch.setenv(name, value)
    return rows


def test_build_app_bm25_mode_serves_bm25(tmp_path, monkeypatch):
    from backend.app import build_app

    _serving_env(tmp_path, monkeypatch, "bm25")
    health = TestClient(build_app()).get("/health").json()
    assert health == {"status": "ok", "chunks": 3}


def test_build_app_hybrid_mode_starts_background_load(tmp_path, monkeypatch):
    import threading

    import rag.embed
    from backend.app import build_app

    rows = _serving_env(tmp_path, monkeypatch, "hybrid")
    gate = threading.Event()

    class FakeEmbedder:
        def __init__(self, cache_dir=None):
            gate.wait(5)

        def embed_documents(self, texts):
            return rows[:1]

        def embed_query(self, text):
            return rows[0]

    monkeypatch.setattr(rag.embed, "Embedder", FakeEmbedder)
    try:
        client = TestClient(build_app())  # returns while the fake load is still blocked
        assert client.get("/health").json()["dense"] == "loading"
    finally:
        gate.set()
    for _ in range(200):
        if client.get("/health").json()["retrieval"] == "hybrid":
            break
        threading.Event().wait(0.01)
    assert client.get("/health").json() == {"status": "ok", "chunks": 3, "retrieval": "hybrid"}


def test_build_app_survives_damaged_dense_meta(tmp_path, monkeypatch):
    from backend.app import build_app

    _serving_env(tmp_path, monkeypatch, "hybrid")
    (tmp_path / "dense" / "meta.json").write_text("[]", encoding="utf-8")
    health = TestClient(build_app()).get("/health").json()
    assert health["retrieval"] == "bm25" and health["dense"] == "off"


def test_an_unexpected_error_is_logged_without_its_message(caplog):
    message = " ".join(("api-key=SECRET123", "How do I secret?"))  # not in the raising line, which the stack quotes

    class Broken:
        def stream(self, messages):
            raise RuntimeError(message)
            yield ""

    resp = _client(llm=Broken()).post("/query", json={"question": "How do I secret?"})
    assert _events(resp)[-1]["type"] == "error"
    assert "RuntimeError" in caplog.text and "SECRET123" not in caplog.text and "How do I secret" not in caplog.text
    assert "test_app.py" in caplog.text  # the stack is still there to debug with
