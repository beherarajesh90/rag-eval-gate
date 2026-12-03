"""Sparse BM25 vectors from fastembed's Qdrant/bm25 (fake model unless RUN_MODEL_TESTS=1)."""

import numpy as np
import pytest

from rag.sparse import SparseEmbedder


class _Emb:
    def __init__(self, idx, val):
        self.indices, self.values = np.array(idx), np.array(val)


class FakeModel:
    def __init__(self):
        self.calls = []

    def embed(self, texts, **kw):
        self.calls.append(("embed", list(texts)))
        return [_Emb([1, 7], [0.5, 1.5]) for _ in texts]

    def query_embed(self, texts, **kw):
        self.calls.append(("query", list(texts)))
        return [_Emb([7], [1.0]) for _ in texts]


def test_documents_and_queries_become_sparse_vectors():
    model = FakeModel()
    e = SparseEmbedder(model)
    docs = e.embed_documents(["a", "b"])
    q = e.embed_query("cors")
    assert [d.indices for d in docs] == [[1, 7], [1, 7]] and docs[0].values == [0.5, 1.5]
    assert all(isinstance(i, int) for i in docs[0].indices) and all(isinstance(v, float) for v in docs[0].values)
    assert (q.indices, q.values) == ([7], [1.0])
    assert model.calls == [("embed", ["a", "b"]), ("query", ["cors"])]


@pytest.mark.model
def test_real_bm25_model():
    e = SparseEmbedder()
    assert e.embed_query("CORS middleware").indices
    assert e.embed_query("?").indices == []
