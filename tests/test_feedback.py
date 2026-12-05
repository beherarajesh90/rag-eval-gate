"""Thumbs feedback (P5): answer ids on `done`, POST /feedback, the answer log and the stores."""

import json
import uuid
from dataclasses import replace

import pytest
from fastapi.testclient import TestClient

from backend.app import create_app
from backend.feedback import AnswerLog, MemoryFeedbackStore, QdrantFeedbackStore
from rag.config import Settings
from tests.test_app import BASE, ORIGIN, FakeIndex, FakeLLM


class EmptyIndex(FakeIndex):
    def search(self, query, k, project=None):
        return []


class BrokenStore:
    def add(self, record):
        raise RuntimeError("cluster down")


def _app(settings: Settings = BASE, index=None, llm=None, store=None):
    store = store if store is not None else MemoryFeedbackStore()
    client = TestClient(create_app(settings, index or FakeIndex(), llm or FakeLLM(), feedback_store=store))
    return client, store


def _done(resp) -> dict:
    events = [json.loads(line[6:]) for line in resp.text.split("\n") if line.startswith("data: ")]
    return events[-1]


def _ask(client, question="Email me at a@b.com: how do I use X?"):
    return _done(client.post("/query", json={"question": question}))


def test_done_carries_an_answer_id():
    client, _ = _app()
    done = _ask(client)
    assert done["type"] == "done" and uuid.UUID(done["answer_id"])


def test_abstention_also_carries_an_answer_id():
    client, _ = _app(index=EmptyIndex())
    assert "answer_id" in _ask(client)


def test_error_stream_has_no_answer_id():
    client, _ = _app(llm=FakeLLM(fail=True))
    last = _done(client.post("/query", json={"question": "How?"}))
    assert last["type"] == "error" and "answer_id" not in last


def test_feedback_stores_the_servers_record_with_a_redacted_question():
    client, store = _app()
    aid = _ask(client)["answer_id"]
    resp = client.post("/feedback", json={"answer_id": aid, "rating": "down"})
    assert resp.status_code == 204
    rec = store.records[aid]
    assert rec["rating"] == "down" and rec["answer_id"] == aid
    assert rec["question"] == "Email me at [email]: how do I use X?"
    assert rec["answer"] == "Use X [1]."
    assert rec["retrieved"] == ["docs/en/docs/p.md#a"] and rec["cited"] == ["docs/en/docs/p.md#a"]
    assert rec["model"] == BASE.generator_model and rec["retrieval"] == "bm25"
    assert rec["created_at"].endswith("+00:00")


def test_second_rating_for_the_same_answer_overwrites():
    client, store = _app()
    aid = _ask(client)["answer_id"]
    client.post("/feedback", json={"answer_id": aid, "rating": "up"})
    client.post("/feedback", json={"answer_id": aid, "rating": "down"})
    assert len(store.records) == 1 and store.records[aid]["rating"] == "down"


def test_feedback_rejects_unknown_ids_bad_ratings_and_free_text():
    client, _ = _app()
    aid = _ask(client)["answer_id"]
    assert client.post("/feedback", json={"answer_id": str(uuid.uuid4()), "rating": "up"}).status_code == 404
    assert client.post("/feedback", json={"answer_id": aid, "rating": "meh"}).status_code == 422
    assert client.post("/feedback", json={"answer_id": "not-a-uuid", "rating": "up"}).status_code == 422
    assert client.post("/feedback", json={"answer_id": aid, "rating": "up", "comment": "x"}).status_code == 422


def test_feedback_has_its_own_per_ip_limit():
    client, _ = _app(replace(BASE, feedback_per_minute=2))
    aid = _ask(client)["answer_id"]
    codes = [client.post("/feedback", json={"answer_id": aid, "rating": "up"}).status_code for _ in range(3)]
    assert codes == [204, 204, 429]
    assert client.post("/query", json={"question": "How?"}).status_code == 200  # query quota untouched


def test_feedback_daily_cap():
    client, _ = _app(replace(BASE, feedback_daily_cap=1))
    aid = _ask(client)["answer_id"]
    assert client.post("/feedback", json={"answer_id": aid, "rating": "up"}).status_code == 204
    assert client.post("/feedback", json={"answer_id": aid, "rating": "up"}).status_code == 429


def test_unknown_ids_do_not_use_up_the_daily_cap():
    client, _ = _app(replace(BASE, feedback_daily_cap=1, feedback_per_minute=100))
    for _ in range(5):
        assert client.post("/feedback", json={"answer_id": str(uuid.uuid4()), "rating": "up"}).status_code == 404
    aid = _ask(client)["answer_id"]
    assert client.post("/feedback", json={"answer_id": aid, "rating": "up"}).status_code == 204


def test_one_client_cannot_drain_the_daily_total():
    client, _ = _app(replace(BASE, feedback_per_ip_per_day=1, feedback_per_minute=100))
    aid = _ask(client)["answer_id"]
    a = {"X-Forwarded-For": "1.1.1.1"}
    assert client.post("/feedback", json={"answer_id": aid, "rating": "up"}, headers=a).status_code == 204
    assert client.post("/feedback", json={"answer_id": aid, "rating": "up"}, headers=a).status_code == 429
    other = {"X-Forwarded-For": "2.2.2.2"}
    assert client.post("/feedback", json={"answer_id": aid, "rating": "down"}, headers=other).status_code == 204


def test_stored_answer_is_redacted_too():
    client, store = _app(llm=FakeLLM(deltas=("Write to a@b.com ", "[1].")))
    aid = _ask(client, "How?")["answer_id"]
    client.post("/feedback", json={"answer_id": aid, "rating": "down"})
    assert store.records[aid]["answer"] == "Write to [email] [1]."


def test_store_failure_returns_503_and_queries_still_work():
    client, _ = _app(store=BrokenStore())
    aid = _ask(client)["answer_id"]
    assert client.post("/feedback", json={"answer_id": aid, "rating": "up"}).status_code == 503
    assert _ask(client)["type"] == "done"


def test_feedback_preflight_allowed_from_the_site():
    client, _ = _app()
    resp = client.options("/feedback", headers={"Origin": ORIGIN, "Access-Control-Request-Method": "POST",
                                                 "Access-Control-Request-Headers": "content-type"})
    assert resp.status_code == 200 and resp.headers["access-control-allow-origin"] == ORIGIN


def test_answer_log_expires_and_evicts_oldest():
    now = [0.0]
    log = AnswerLog(capacity=2, ttl_seconds=60, clock=lambda: now[0])
    log.put("a", {"n": 1})
    log.put("b", {"n": 2})
    log.put("c", {"n": 3})
    assert log.get("a") is None and log.get("b") == {"n": 2}
    now[0] = 61
    assert log.get("c") is None


def test_qdrant_store_creates_collection_and_upserts_by_answer_id(tmp_path):
    qdrant_client = pytest.importorskip("qdrant_client")
    client = qdrant_client.QdrantClient(path=str(tmp_path / "q"))
    try:
        store = QdrantFeedbackStore(lambda: client)
        aid = str(uuid.uuid4())
        store.add({"answer_id": aid, "rating": "up"})
        store.add({"answer_id": aid, "rating": "down"})
        assert client.count(QdrantFeedbackStore.COLLECTION).count == 1
        assert client.retrieve(QdrantFeedbackStore.COLLECTION, [aid])[0].payload["rating"] == "down"
    finally:
        client.close()


def test_qdrant_store_indexes_rating_for_filtering():
    """Qdrant Cloud refuses a filter on a field without a payload index (local mode neither
    checks nor reports indexes, so a spy stands in for the server here)."""
    from backend.feedback import ensure_collection

    class Spy:
        def __init__(self):
            self.created, self.indexed = [], []

        def collection_exists(self, name):
            return bool(self.created)

        def create_collection(self, name, vectors_config):
            self.created.append(name)

        def get_collection(self, name):
            return type("Info", (), {"payload_schema": {"rating": "keyword"} if self.indexed else {}})()

        def create_payload_index(self, name, field, schema):
            self.indexed.append((name, field, str(schema)))

    spy = Spy()
    ensure_collection(spy)
    ensure_collection(spy)  # idempotent: a second call creates nothing new
    assert spy.created == ["feedback-v1"]
    assert [(n, f) for n, f, _ in spy.indexed] == [("feedback-v1", "rating")] and "keyword" in spy.indexed[0][2].lower()
