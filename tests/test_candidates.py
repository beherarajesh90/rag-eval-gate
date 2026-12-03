"""Bake-off candidate registry, cached embedding and parity (fakes, tmp cache)."""

import numpy as np
import pytest

from evals.candidates import DENSE, SPARSE, CandidateFailed, DenseCandidate, check_parity, embed_cached
from rag.embed import QUERY_INSTRUCTION

BY_NAME = {c.name: c for c in DENSE}


def test_registry_is_consistent():
    assert len(BY_NAME) == len(DENSE) == 9
    assert {c.tier for c in DENSE} <= {0, 1, 2, 3}
    assert BY_NAME["bge-small"].query_prefix == QUERY_INSTRUCTION and BY_NAME["bge-small"].model_id == "BAAI/bge-small-en-v1.5"
    a, b = BY_NAME["qwen3-0.6b"], BY_NAME["qwen3-0.6b-ollama"]
    assert (a.query_prefix, a.dim) == (b.query_prefix, b.dim) and (a.runtime, b.runtime) == ("fastembed", "ollama")
    assert {c.name: c.idf for c in SPARSE} == {"bm25s": False, "qdrant-bm25": True, "splade-pp": False, "minicoil": True}
    assert {c.runtime for c in DENSE} == {"fastembed", "ollama", "openrouter", "openai"}


def test_cache_keys_separate_runtime_model_and_role():
    a, b = BY_NAME["qwen3-0.6b"], BY_NAME["qwen3-0.6b-ollama"]
    assert a.cache_key("doc") != a.cache_key("query")
    assert a.cache_key("doc") != b.cache_key("doc")
    assert a.cache_key("doc") == "fastembed:Qwen/Qwen3-Embedding-0.6B:doc"


CAND = DenseCandidate("fake", "fastembed", "fake/model", 4, 0, 0.0)


class Counting:
    def __init__(self, dim=4, fail_on_call=None):
        self.dim, self.fail_on_call, self.doc_calls, self.texts = dim, fail_on_call, 0, []

    def _row(self, t):
        v = np.zeros(self.dim, dtype=np.float32)
        v[hash(t) % self.dim] = 1.0
        return v

    def embed_documents(self, texts):
        self.doc_calls += 1
        if self.doc_calls == self.fail_on_call:
            raise ConnectionError("dropped")
        self.texts.extend(texts)
        return np.stack([self._row(t) for t in texts])

    def embed_query(self, text):
        self.texts.append(text)
        return self._row(text)


def test_embed_cached_calls_the_model_once(tmp_path):
    texts = [f"t{i}" for i in range(10)]
    e = Counting()
    first = embed_cached(CAND, e, texts, "doc", tmp_path / "c.sqlite")
    calls = e.doc_calls
    second = embed_cached(CAND, e, texts, "doc", tmp_path / "c.sqlite")
    assert calls == 1 and e.doc_calls == 1
    assert np.array_equal(first, second) and first.shape == (10, 4)
    q = embed_cached(CAND, e, ["t0"], "query", tmp_path / "c.sqlite")  # separate role: embedded again
    assert q.shape == (1, 4) and e.texts.count("t0") == 2


def test_partial_progress_survives_a_failure(tmp_path):
    texts = [f"t{i}" for i in range(200)]  # cache batches of 64: 64, 64, 64, 8
    with pytest.raises(ConnectionError):
        embed_cached(CAND, Counting(fail_on_call=3), texts, "doc", tmp_path / "c.sqlite")
    e = Counting()
    embed_cached(CAND, e, texts, "doc", tmp_path / "c.sqlite")
    assert len(e.texts) == 200 - 128


def test_dimension_mismatch_fails_the_candidate(tmp_path):
    with pytest.raises(CandidateFailed, match=r"fake.*3.*4|fake.*4.*3"):
        embed_cached(CAND, Counting(dim=3), ["a"], "doc", tmp_path / "c.sqlite")
    e = Counting()  # nothing wrong was cached
    embed_cached(CAND, e, ["a"], "doc", tmp_path / "c.sqlite")
    assert e.texts == ["a"]


def test_parity_refuses_drift():
    e = Counting()
    fresh = e.embed_documents(["a"])[0]
    assert check_parity(CAND, e, "a", fresh) >= 0.99
    other = np.roll(fresh, 1)
    with pytest.raises(CandidateFailed, match="parity"):
        check_parity(CAND, e, "a", other)


def test_rerankers_registry():
    from evals.candidates import RERANKERS

    assert {(r.name, r.kind) for r in RERANKERS} == {("colbert", "colbert"), ("cross-encoder", "cross-encoder")}
    assert {r.model_id for r in RERANKERS} == {"answerdotai/answerai-colbert-small-v1", "BAAI/bge-reranker-v2-m3-int8"}
