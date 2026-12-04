"""Qdrant store: client factory, QdrantIndex, fusion. In-process only (no server, no key)."""

import pytest

import rag.qdrant_store as qs
from rag.config import Settings


def test_open_client_with_url_passes_url_and_key(monkeypatch):
    calls = []
    monkeypatch.setattr(qs, "_client_class", lambda: (lambda *a, **kw: calls.append((a, kw)) or "client"))
    assert qs.open_client(Settings(qdrant_url="https://abc.cloud.qdrant.io:6333", qdrant_api_key="secret")) == "client"
    assert calls == [((), {"url": "https://abc.cloud.qdrant.io:6333", "api_key": "secret", "timeout": 5})]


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


# --- QdrantHybrid ------------------------------------------------------------------------

import zlib  # noqa: E402

from rag.fusion import rrf  # noqa: E402

WORDS = ["cors origin browser", "path route braces", "background tasks later", "cors middleware setup", "response status code", "path parameters types"]
CH2 = [Chunk(f"h{i}", "a" if i < 4 else "b", f"q{i}.md", ("T",), f"x{i}", "u", WORDS[i]) for i in range(6)]


def _sv(words, weight):
    from qdrant_client import models as m

    idx = sorted({zlib.crc32(w.encode()) for w in words})
    return m.SparseVector(indices=idx, values=[weight + 0.1 * n for n in range(len(idx))])


class FakeSparse:
    def embed_documents(self, texts):
        return [_sv(t.split(), 1.0 + 0.37 * i) for i, t in enumerate(texts)]

    def embed_query(self, text):
        from qdrant_client import models as m

        words = [w.strip("?") for w in text.lower().split() if w.strip("?")]
        return m.SparseVector(indices=sorted({zlib.crc32(w.encode()) for w in words}), values=[1.0] * len({zlib.crc32(w.encode()) for w in words}))


class FakeDense:
    def __init__(self, vector, probe=None):
        self.vector, self.probe = vector, probe

    def embed_query(self, text):
        return self.vector

    def embed_documents(self, texts):
        return np.stack([self.probe if self.probe is not None else V[0] for _ in texts])


def _top_cosine(target):
    """A unit query whose cosine with V[0] is `target` and near 0 with the other rows."""
    rng = np.random.default_rng(3)
    o = rng.normal(size=DIM)
    for row in V:
        o -= np.dot(o, row) * row
    o /= np.linalg.norm(o)
    return (target * V[0] + np.sqrt(1 - target**2) * o).astype(np.float32)


def _hybrid(client, dense_vector, **kw):
    index = qs.QdrantIndex.build(client, CH2, V, sparse=FakeSparse().embed_documents([c.text for c in CH2]))
    h = qs.QdrantHybrid(index, FakeDense(dense_vector), FakeSparse(), **kw)
    h.load()
    return index, h


def test_fusion_inside_qdrant_equals_our_rrf(client):
    query = "cors path"
    index, h = _hybrid(client, V[2])
    got = h.search(query, 5)
    dense = index.search(V[2], 20)
    sparse_pts = client.query_points(index.name, query=FakeSparse().embed_query(query), using=qs.SPARSE, limit=20, with_payload=True).points
    sparse = [qs.Hit(chunk=qs._chunk(p.payload), score=p.score, rank=n) for n, p in enumerate(sparse_pts, start=1)]
    want = rrf([sparse, dense], 5, 60)  # served order: lexical first
    assert [x.chunk.id for x in got] == [x.chunk.id for x in want]
    assert [x.score for x in got] == pytest.approx([x.score for x in want], abs=1e-9)
    assert h.status() == {"retrieval": "qdrant-hybrid"}


def test_fusion_ties_follow_the_served_order(client):
    # candidates=1: the dense winner and the sparse winner both sit at rank 1 and tie.
    index = qs.QdrantIndex.build(client, CH2, V, sparse=FakeSparse().embed_documents([c.text for c in CH2]))
    h = qs.QdrantHybrid(index, FakeDense(V[2]), FakeSparse(), candidates=1)
    h.load()
    got = [x.chunk.id for x in h.search("path", 1)]  # k=1 keeps both prefetches at depth 1
    dense = index.search(V[2], 1)
    sparse_pts = client.query_points(index.name, query=FakeSparse().embed_query("path"), using=qs.SPARSE, limit=1, with_payload=True).points
    sparse = [qs.Hit(chunk=qs._chunk(p.payload), score=p.score, rank=1) for p in sparse_pts]
    assert dense[0].chunk.id != sparse[0].chunk.id
    assert got == [x.chunk.id for x in rrf([sparse, dense], 1, 60)] == [sparse[0].chunk.id]


def test_fused_results_respect_project(client):
    _, h = _hybrid(client, V[5])
    assert {x.chunk.project for x in h.search("path cors", 4, project="b")} == {"b"}


def test_gate_matches_hybrid_retriever(client):
    _, strong = _hybrid(client, _top_cosine(0.9))
    assert strong.search("how?", 3) == []  # nothing searchable: no results whatever dense says
    assert strong.search("zebra", 3) != []  # no lexical match, dense strong enough
    client.delete_collection(qs.collection_name(CH2))
    _, weak = _hybrid(client, _top_cosine(0.5))
    assert weak.search("zebra", 3) == []
    assert weak.search("cors", 3) != []


def test_search_needs_load_and_parity(client):
    index = qs.QdrantIndex.build(client, CH2, V, sparse=FakeSparse().embed_documents([c.text for c in CH2]))
    h = qs.QdrantHybrid(index, FakeDense(V[0], probe=_vecs(1, seed=11)[0]), FakeSparse())
    with pytest.raises(RuntimeError, match="not loaded"):
        h.search("cors", 3)
    h.load()
    assert h.status()["retrieval"] != "qdrant-hybrid"
    with pytest.raises(RuntimeError, match="not loaded"):
        h.search("cors", 3)


def test_open_client_timeout_override_for_uploads(monkeypatch):
    calls = []
    monkeypatch.setattr(qs, "_client_class", lambda: (lambda *a, **kw: calls.append(kw) or "client"))
    qs.open_client(Settings(qdrant_url="https://abc.cloud.qdrant.io:6333"), timeout=qs.UPLOAD_TIMEOUT)
    assert calls[0]["timeout"] == qs.UPLOAD_TIMEOUT == 60
