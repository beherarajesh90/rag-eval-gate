"""Embedder wrapper around fastembed's bge-small (fake model unless RUN_MODEL_TESTS=1)."""

import numpy as np
import pytest

from rag.embed import DIM, QUERY_INSTRUCTION, Embedder


class FakeModel:
    def __init__(self):
        self.passages: list[str] = []
        self.queries: list[str] = []

    def _vec(self, text):
        v = np.zeros(DIM, dtype=np.float64)
        if text.strip():
            v[len(text) % DIM] = 3.0
            v[0] += 4.0
        return v

    def passage_embed(self, texts):
        self.passages.extend(texts)
        for t in texts:
            yield self._vec(t)

    def query_embed(self, texts):
        self.queries.extend(texts)
        for t in texts:
            yield self._vec(t)


def test_query_gets_instruction_prefix_and_documents_do_not():
    model = FakeModel()
    e = Embedder(model)
    e.embed_query("enable cors")
    e.embed_documents(["CORS middleware"])
    assert model.queries == [QUERY_INSTRUCTION + "enable cors"]
    assert model.passages == ["CORS middleware"]


def test_outputs_are_normalized_float32_with_expected_shapes():
    e = Embedder(FakeModel())
    docs = e.embed_documents(["alpha", "beta gamma", "   "])
    assert docs.shape == (3, DIM) and docs.dtype == np.float32
    assert np.allclose(np.linalg.norm(docs[:2], axis=1), 1.0, atol=1e-6)
    assert not np.isnan(docs).any()
    assert np.all(docs[2] == 0)
    q = e.embed_query("question")
    assert q.shape == (DIM,) and q.dtype == np.float32
    assert np.isclose(np.linalg.norm(q), 1.0, atol=1e-6)


def test_empty_document_list_returns_empty_matrix():
    assert Embedder(FakeModel()).embed_documents([]).shape == (0, DIM)


@pytest.mark.model
def test_real_model_similarity_ranks_paraphrase_first():
    e = Embedder()
    q = e.embed_query("allow requests from another website")
    docs = e.embed_documents(
        [
            "CORS: configure CORSMiddleware with the allowed origins so browsers can call your API from other domains.",
            "Path parameters: declare a variable in the path and receive it as a function argument.",
        ]
    )
    sims = docs @ q
    assert sims[0] > sims[1]


def test_threads_argument_reaches_the_model(monkeypatch):
    import fastembed

    calls = []
    monkeypatch.setattr(fastembed, "TextEmbedding", lambda name, **kw: calls.append(kw) or FakeModel())
    Embedder(threads=None)
    Embedder()
    assert [c["threads"] for c in calls] == [None, 1]
