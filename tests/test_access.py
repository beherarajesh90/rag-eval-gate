"""Restricted passages reach a verified member and nobody else.

The "leak" tests run every golden question, and questions written to find the internal
documents, through the app and check what leaves it.
"""

import json
import logging
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.app import create_app
from backend.feedback import MemoryFeedbackStore
from evals.golden.schema import read_items
from rag.access import MemberRetriever, load_internal
from rag.build_internal import SOURCE_DIR, internal_chunks
from rag.build_chunks import read_chunks
from rag.dense import DenseIndex
from rag.hybrid import HybridRetriever
from rag.types import Chunk, Hit
from tests.test_app import BASE, FakeLLM
from tests.test_auth import token, verifier

ROOT = Path(__file__).resolve().parents[1]
INTERNAL_QUESTIONS = (
    "Which origins does the Lanternfish CORS policy allow?",
    "How many Uvicorn workers should a production service start?",
    "What do I do when the API returns 500?",
    "What must never be logged?",
    "How long are access tokens accepted?",
)
SECRETS = ("lanternfish", "LF-DEP", "LF-SEC", "LF-OPS", "data/internal")


class Public:
    def search(self, query, k, project=None):
        return [Hit(Chunk(f"p{n}", "fastapi", f"docs/{n}.md", ("T",), f"a{n}", f"https://x/{n}", f"public text {n}"),
                    1.0, n) for n in range(1, k + 1)]

    def __len__(self):
        return 7


class Spy:
    def __init__(self, inner):
        self.inner, self.queries = inner, []

    def search(self, query, k, project=None):
        self.queries.append(query)
        return self.inner.search(query, k, project)


@pytest.fixture(scope="module")
def internal():
    return load_internal(SOURCE_DIR)  # BM25 only: no embedder is given, so this needs no model


def _app(internal, **kw):
    spy = Spy(internal)
    kw.setdefault("verifier", verifier())
    app = create_app(BASE, Public(), FakeLLM(), internal=spy, **kw)
    return TestClient(app), spy


def _ask(client, question, headers=None, **body):
    return client.post("/query", json={"question": question, **body}, headers=headers or {})


def _member():
    return {"Authorization": f"Bearer {token()}"}


def _questions():
    return [i.question for i in read_items(ROOT / "evals" / "golden" / "v0" / "items.jsonl")] + list(INTERNAL_QUESTIONS)


def _unlimited():
    from dataclasses import replace

    return replace(BASE, per_ip_per_minute=10_000, per_ip_per_day=10_000, daily_cap=10_000)


@pytest.mark.parametrize("headers", [{}, {"Authorization": f"Bearer {token(granted=())}"}], ids=["anonymous", "no-role"])
def test_nothing_internal_leaves_the_app_for_other_callers(headers, internal):
    spy = Spy(internal)
    client = TestClient(create_app(_unlimited(), Public(), FakeLLM(), internal=spy, verifier=verifier()))
    for question in _questions():
        for body in ({}, {"project": "fastapi"}):
            sent = client.post("/query", json={"question": question, **body}, headers=headers).text
            citations = sent.split("\n\n")[0].lower()
            assert not any(s.lower() in citations for s in SECRETS), question
    assert spy.queries == []  # the internal index was never even searched


def test_asking_for_the_internal_project_is_not_access(internal):
    client, spy = _app(internal)
    assert client.post("/query", json={"question": "CORS?", "project": "internal"}).status_code == 422
    assert spy.queries == []


def test_a_member_finds_internal_passages_beside_public_ones(internal):
    client, spy = _app(internal)
    for question in INTERNAL_QUESTIONS:
        first = _ask(client, question, _member()).text.split("\n\n")[0]
        items = json.loads(first.removeprefix("data: "))["items"]
        sources = [i["source"] for i in items]
        assert any(s.startswith("data/internal/") for s in sources), question
        assert any(s.startswith("docs/") for s in sources), question
    assert len(spy.queries) == len(INTERNAL_QUESTIONS)


def test_a_bad_token_is_refused_before_any_search(internal):
    client, spy = _app(internal)
    r = _ask(client, "CORS?", {"Authorization": "Bearer nonsense"})
    assert r.status_code == 401 and spy.queries == []
    assert client.get("/me", headers={"Authorization": "Bearer nonsense"}).status_code == 401


def test_me_reports_the_role(internal):
    client, _ = _app(internal)
    assert client.get("/me").json() == {"role": "public"}
    assert client.get("/me", headers=_member()).json() == {"role": "staff"}


def test_without_configuration_a_header_changes_nothing(internal):
    client, spy = _app(internal, verifier=None)
    r = _ask(client, INTERNAL_QUESTIONS[0], {"Authorization": f"Bearer {token()}"})
    assert r.status_code == 200 and "data/internal" not in r.text and spy.queries == []


def test_the_browser_may_send_the_header(internal):
    client, _ = _app(internal)
    r = client.options("/query", headers={"Origin": BASE.allowed_origin, "Access-Control-Request-Method": "POST",
                                          "Access-Control-Request-Headers": "authorization,content-type"})
    assert r.status_code == 200 and "authorization" in r.headers["access-control-allow-headers"].lower()


def test_the_log_says_which_access_but_never_the_token(internal, caplog):
    client, _ = _app(internal)
    t = token()
    with caplog.at_level(logging.DEBUG):
        _ask(client, "CORS?", {"Authorization": f"Bearer {t}"})
        _ask(client, "CORS?")
    lines = [r.getMessage() for r in caplog.records if r.name == "backend.observe"]
    assert "access=staff" in lines[0] and "access=public" in lines[1]
    assert t not in caplog.text and t.split(".")[2] not in caplog.text and "user-1" not in caplog.text


def test_a_member_rating_is_marked_so_it_stays_out_of_the_golden_set(internal):
    from evals.promote_failure import candidates

    store = MemoryFeedbackStore()
    client, _ = _app(internal, feedback_store=store)
    for headers in (_member(), {}):
        done = [json.loads(line[6:]) for line in _ask(client, "CORS?", headers).text.split("\n\n") if line][-1]
        assert client.post("/feedback", json={"answer_id": done["answer_id"], "rating": "down"}).status_code == 204
    records = list(store.records.values())
    assert [r["access"] for r in records] == ["staff", "public"]
    for i, r in enumerate(records):
        r["question"] = f"question {i}"
    picked = candidates(records, existing_ids=set(), golden_questions=set())
    assert [c["feedback_id"] for c in picked] == [records[1]["answer_id"]]


def test_the_committed_internal_chunks_and_vectors_match_the_documents():
    chunks = read_chunks(SOURCE_DIR / "chunks.jsonl")
    assert chunks == internal_chunks(), "stale: run python -m rag.build_internal"
    assert len(DenseIndex.load(SOURCE_DIR / "dense", chunks)) == len(chunks)  # raises if they differ
    assert all(c.project == "internal" for c in chunks)


def test_every_internal_document_says_it_is_fictional():
    for path in SOURCE_DIR.glob("*.md"):
        assert "Fictional document" in path.read_text(encoding="utf-8"), path.name


class _Embedder:
    def __init__(self, vectors, query):
        self._vectors, self._query = vectors, query

    def embed_documents(self, texts):
        return [self._vectors[0]]

    def embed_query(self, text):
        return self._query


def test_an_unrelated_question_brings_a_member_no_internal_passage():
    """With the model loaded, the internal side answers only when it is confident."""
    import numpy as np

    chunks = read_chunks(SOURCE_DIR / "chunks.jsonl")
    dense = DenseIndex.load(SOURCE_DIR / "dense", chunks)
    far = np.zeros(384, dtype=np.float32)  # cosine 0 with every chunk
    vectors = [dense.vector(i) for i in range(len(dense))]
    retriever = load_internal(SOURCE_DIR, lambda: _Embedder(vectors, far))
    retriever.load()  # as the background thread does, but now
    assert retriever.search("How do I configure CORS origins?", 4) == []
    assert MemberRetriever(Public(), retriever).search("How do I configure CORS origins?", 4)[0].chunk.id == "p1"


class Scored:
    """A retriever whose scores are cosines (or not, as when it fell back to BM25)."""

    def __init__(self, prefix, scores, cosine=True):
        self.prefix, self.scores, self.cosine = prefix, scores, cosine

    def search_scored(self, query, k, project=None):
        hits = [Hit(Chunk(f"{self.prefix}{n}", "p", f"{self.prefix}/{n}.md", ("T",), "a", "u", "t"), s, n)
                for n, s in enumerate(self.scores, start=1)]
        return hits[:k], self.cosine

    def search(self, query, k, project=None):
        return self.search_scored(query, k, project)[0]


def _ids(hits):
    assert [h.rank for h in hits] == list(range(1, len(hits) + 1))
    return [h.chunk.id for h in hits]


def test_a_weaker_internal_passage_does_not_push_out_a_public_one():
    member = MemberRetriever(Scored("p", [0.78, 0.77, 0.76, 0.75]), Scored("i", [0.65]))
    assert _ids(member.search("q", 4)) == ["p1", "p2", "p3", "p4"]


def test_internal_passages_that_score_higher_come_first():
    member = MemberRetriever(Scored("p", [0.70, 0.69, 0.68, 0.67]), Scored("i", [0.80, 0.685]))
    assert _ids(member.search("q", 4)) == ["i1", "p1", "p2", "i2"]


def test_scores_of_different_kinds_are_fused_by_rank_instead():
    member = MemberRetriever(Scored("p", [9.1, 8.0], cosine=False), Scored("i", [0.8, 0.7]))
    assert _ids(member.search("q", 4)) == ["i1", "p1", "i2", "p2"]


def test_the_retriever_says_whether_its_scores_are_cosines():
    import numpy as np

    from rag.bm25 import BM25Index

    chunks = read_chunks(SOURCE_DIR / "chunks.jsonl")
    dense = DenseIndex.load(SOURCE_DIR / "dense", chunks)
    vectors = [dense.vector(i) for i in range(len(dense))]
    for fuse, cosine in ((False, True), (True, False)):
        retriever = HybridRetriever(BM25Index.build(chunks), dense, lambda: _Embedder(vectors, dense.vector(1)), fuse=fuse)
        assert retriever.search_scored("logging rules", 2)[1] is False  # not loaded yet: BM25
        retriever.load()
        assert retriever.search_scored("logging rules", 2)[1] is cosine
