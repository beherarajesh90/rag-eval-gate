"""In-memory Qdrant with one named vector per candidate (bake-off, P1e part 2)."""

import numpy as np
import pytest

from evals.bakeoff_store import BakeoffStore
from rag.bm25 import BM25Index
from rag.fusion import rrf
from rag.hybrid import HybridRetriever
from test_qdrant_store import CH2, V, FakeDense, FakeSparse, _same_ranking, _vecs


def _numpy_hits(store, vectors, q, k):
    from rag.dense import DenseIndex

    return DenseIndex(vectors, CH2).search(q, k)


def test_dense_names_are_independent():
    W = _vecs(seed=7)
    store = BakeoffStore.build(CH2, dense={"x": V, "y": W})
    for q in (V[1], W[3]):
        _same_ranking(store.dense("x", q, 6), _numpy_hits(store, V, q, 6))
        _same_ranking(store.dense("y", q, 6), _numpy_hits(store, W, q, 6))


def test_sparse_idf_flag():
    from qdrant_client import models as m

    docs = [m.SparseVector(indices=[1], values=[2.0 if i == 0 else 0.1]) for i in range(5)] + [m.SparseVector(indices=[2], values=[1.0])]
    q = m.SparseVector(indices=[1, 2], values=[1.0, 1.0])
    store = BakeoffStore.build(CH2, dense={"x": V}, sparse={"raw": (docs, False), "idf": (docs, True)})
    assert store.sparse("raw", q, 1)[0].chunk.id == "h0"  # weight 2.0 beats 1.0
    assert store.sparse("idf", q, 1)[0].chunk.id == "h5"  # the rare term outweighs the common one


def test_fused_equals_our_rrf():
    sparse = FakeSparse()
    store = BakeoffStore.build(CH2, dense={"x": V}, sparse={"bm25": (sparse.embed_documents([c.text for c in CH2]), True)})
    qs = sparse.embed_query("cors path")
    got = store.fused("x", V[2], "bm25", qs, 5)
    want = rrf([store.sparse("bm25", qs, 20), store.dense("x", V[2], 20)], 5, 60)
    assert [h.chunk.id for h in got] == [h.chunk.id for h in want]
    assert [h.score for h in got] == pytest.approx([h.score for h in want], abs=1e-9)
    assert [h.rank for h in got] == list(range(1, len(got) + 1))


def test_colbert_reranks_the_given_candidates():
    rng = np.random.default_rng(5)
    multi = [rng.normal(size=(int(rng.integers(2, 6)), 96)).astype(np.float32) for _ in CH2]
    store = BakeoffStore.build(CH2, dense={"x": V}, colbert={"col": multi})
    q = rng.normal(size=(3, 96)).astype(np.float32)
    candidates = store.dense("x", V[0], 4)

    def unit(a):
        return a / np.linalg.norm(a, axis=1, keepdims=True)

    maxsim = {c.id: float(np.sum(np.max(unit(q) @ unit(multi[i]).T, axis=1))) for i, c in enumerate(CH2)}
    got = store.rerank("col", q, candidates, 3)
    want = sorted((h.chunk.id for h in candidates), key=lambda cid: -maxsim[cid])[:3]
    assert [h.chunk.id for h in got] == want
    assert [h.score for h in got] == pytest.approx([maxsim[c] for c in want], abs=1e-4)


def test_view_runs_hybrid_retriever():
    store = BakeoffStore.build(CH2, dense={"x": V})
    view = store.view("x")
    assert len(view) == 6 and view.chunk(2).id == "h2" and np.allclose(view.vector(2), V[2], atol=1e-6)
    r = HybridRetriever(BM25Index.build(CH2), view, lambda: FakeDense(V[2]), min_dense_score=-1.0)
    r.load()
    assert r.status()["retrieval"] == "hybrid" and r.search("cors", 3)


def test_row_count_mismatch_names_the_vector():
    with pytest.raises(ValueError, match="d_x"):
        BakeoffStore.build(CH2, dense={"x": V[:5]})
