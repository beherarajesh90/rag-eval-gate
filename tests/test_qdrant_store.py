"""Qdrant store: client factory, QdrantIndex, fusion. In-process only (no server, no key)."""

import pytest

import rag.qdrant_store as qs
from rag.config import Settings


def test_open_client_with_url_passes_url_and_key(monkeypatch):
    calls = []
    monkeypatch.setattr(qs, "_client_class", lambda: (lambda *a, **kw: calls.append((a, kw)) or "client"))
    assert qs.open_client(Settings(qdrant_url="https://abc.cloud.qdrant.io:6333", qdrant_api_key="secret")) == "client"
    assert calls == [((), {"url": "https://abc.cloud.qdrant.io:6333", "api_key": "secret"})]


def test_open_client_local_path_and_memory(tmp_path):
    local = qs.open_client(Settings(qdrant_path=str(tmp_path / "q")))
    try:
        assert local.get_collections().collections == []
    finally:
        local.close()
    mem = qs.open_client(Settings(qdrant_path=":memory:"))
    assert mem.get_collections().collections == []


def test_second_local_client_is_refused(tmp_path):
    first = qs.open_client(Settings(qdrant_path=str(tmp_path / "q")))
    try:
        with pytest.raises(RuntimeError, match="already accessed"):
            qs.open_client(Settings(qdrant_path=str(tmp_path / "q")))
    finally:
        first.close()


def test_describe_target_never_shows_the_key():
    text = qs.describe_target(Settings(qdrant_url="https://abc.cloud.qdrant.io:6333", qdrant_api_key="secret"))
    assert "abc.cloud.qdrant.io" in text and "secret" not in text
    assert qs.describe_target(Settings(qdrant_path="store")) == "local store"


def test_missing_package_message(monkeypatch):
    import builtins

    real = builtins.__import__

    def fake(name, *a, **kw):
        if name.startswith("qdrant_client"):
            raise ImportError(name)
        return real(name, *a, **kw)

    monkeypatch.setattr(builtins, "__import__", fake)
    with pytest.raises(RuntimeError, match=r"\[qdrant\]"):
        qs._client_class()


# --- QdrantIndex -----------------------------------------------------------------------

import numpy as np  # noqa: E402

from rag.bm25 import BM25Index  # noqa: E402
from rag.dense import DenseIndex, DenseUnavailable  # noqa: E402
from rag.embed import DIM  # noqa: E402
from rag.hybrid import HybridRetriever  # noqa: E402
from rag.types import Chunk  # noqa: E402

PROJ = ["a", "a", "a", "b", "b", "b"]
CH = [Chunk(f"c{i}", PROJ[i], f"p{i}.md", ("Top", f"S{i}"), f"s{i}", f"u#{i}", f"text {i}") for i in range(6)]


def _vecs(rows=6, seed=0):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=(rows, DIM)).astype(np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


V = _vecs()


@pytest.fixture
def client():
    from qdrant_client import QdrantClient

    c = QdrantClient(":memory:")
    yield c
    c.close()


def _same_ranking(got, want):
    assert [round(h.score, 5) for h in got] == pytest.approx([round(h.score, 5) for h in want], abs=1e-5)
    for i, (g, w) in enumerate(zip(got, want)):
        neighbors = [want[j].score for j in (i - 1, i + 1) if 0 <= j < len(want)]
        if all(abs(w.score - n) > 1e-6 for n in neighbors):
            assert g.chunk.id == w.chunk.id


def test_search_matches_numpy(client):
    q = qs.QdrantIndex.build(client, CH, V)
    numpy = DenseIndex(V, CH)
    for row in range(6):
        _same_ranking(q.search(V[row], 4), numpy.search(V[row], 4))
    assert [h.rank for h in q.search(V[0], 3)] == [1, 2, 3]


def test_project_filter_applies_before_the_limit(client):
    q = qs.QdrantIndex.build(client, CH, V)
    hits = q.search(V[0], 3, project="b")
    assert [h.chunk.project for h in hits] == ["b", "b", "b"]


def test_chunk_and_vector_round_trip(client):
    q = qs.QdrantIndex.build(client, CH, V)
    assert q.chunk(3) == CH[3] and isinstance(q.chunk(3).heading_path, tuple)
    assert np.allclose(q.vector(3), V[3], atol=1e-6)
    assert len(q) == 6


def test_open_refuses_missing_short_and_mismatched(client):
    with pytest.raises(DenseUnavailable, match=qs.collection_name(CH)):
        qs.QdrantIndex.open(client, CH, V)
    qs.QdrantIndex.build(client, CH, V)
    assert len(qs.QdrantIndex.open(client, CH, V)) == 6
    more = CH + [Chunk("c6", "a", "p6.md", ("Top",), "s6", "u", "t")]
    client_name = qs.collection_name(more)
    with pytest.raises(DenseUnavailable, match=client_name):
        qs.QdrantIndex.open(client, more, _vecs(7))


def test_open_refuses_count_mismatch_under_the_same_name(client, monkeypatch):
    monkeypatch.setattr(qs, "collection_name", lambda chunks: "fastapi-fixed")
    qs.QdrantIndex.build(client, CH[:5], V[:5])
    with pytest.raises(DenseUnavailable, match="count"):
        qs.QdrantIndex.open(client, CH, V)


def test_open_refuses_vectors_that_differ(client):
    bad = V.copy()
    bad[0] = _vecs(1, seed=9)[0]
    qs.QdrantIndex.build(client, CH, bad)
    with pytest.raises(DenseUnavailable, match="parity"):
        qs.QdrantIndex.open(client, CH, V)


def test_build_twice_needs_recreate(client):
    qs.QdrantIndex.build(client, CH, V)
    with pytest.raises(FileExistsError, match=qs.collection_name(CH)):
        qs.QdrantIndex.build(client, CH, V)
    assert len(qs.QdrantIndex.build(client, CH, V, recreate=True)) == 6


def test_uploads_coexist_and_delete_by_project(client):
    q = qs.QdrantIndex.build(client, CH, V)
    up = [Chunk(f"u{i}", "u1", "up.pdf", ("Doc",), "", "u", f"upload {i}") for i in range(2)]
    q.upsert(up, _vecs(2, seed=5))
    assert len(qs.QdrantIndex.open(client, CH, V)) == 6
    assert all(h.chunk.project == "a" for h in q.search(_vecs(2, seed=5)[0], 6, project="a"))
    assert {h.chunk.project for h in q.search(_vecs(2, seed=5)[0], 8)} >= {"u1"}
    q.delete_project("u1")
    assert client.count(qs.collection_name(CH)).count == 6
    q.delete_project("b")
    assert {h.chunk.project for h in q.search(V[0], 6)} == {"a"}


def test_hybrid_retriever_runs_on_qdrant(client):
    from test_hybrid import CHUNKS, TOPIC_AXIS, FakeEmbedder, _axis

    vecs = np.stack([_axis(TOPIC_AXIS[c.id]) for c in CHUNKS])
    results = []
    for dense in (DenseIndex(vecs, CHUNKS), qs.QdrantIndex.build(client, CHUNKS, vecs)):
        r = HybridRetriever(BM25Index.build(CHUNKS), dense, lambda: FakeEmbedder())
        r.load()
        assert r.status()["retrieval"] == "hybrid"
        # Chunks the query does not resemble tie at cosine 0, and Qdrant orders ties differently
        # from numpy (Review Focus 3): compare the winner and the set.
        results.append([(r.search(q, 3)[0].chunk.id, {h.chunk.id for h in r.search(q, 3)}) for q in ("call my API from a website", "do work later", "route string")])
    assert results[0] == results[1]
