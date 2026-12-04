"""Bake-off embedding runtimes, with fakes and httpx.MockTransport: no network, no models."""

import json

import httpx
import numpy as np
import pytest

from evals.embedders import EmbedderUnavailable, FastembedDense, FastembedSparse, OllamaDense, OpenAICompatDense


class FakeDenseModel:
    def __init__(self):
        self.calls = []

    def embed(self, texts, **kw):
        texts = list(texts)
        self.calls.append(texts)
        return iter([np.array([3.0, 4.0]) * (i + 1) for i in range(len(texts))])

    def query_embed(self, texts):  # must never be used: fastembed may add its own prefix here
        raise AssertionError("query_embed called")

    passage_embed = query_embed


def test_fastembed_adds_prefixes_and_normalizes():
    fake = FakeDenseModel()
    e = FastembedDense("m", query_prefix="q: ", doc_prefix="d: ", model=fake)
    docs = e.embed_documents(["a", "b"])
    q = e.embed_query("x")
    assert fake.calls == [["d: a", "d: b"], ["q: x"]]
    assert docs.dtype == np.float32 and docs.shape == (2, 2)
    assert np.allclose(np.linalg.norm(docs, axis=1), 1, atol=1e-6) and abs(np.linalg.norm(q) - 1) < 1e-6


class Sparse:
    def __init__(self, idx, val):
        self.indices, self.values = np.array(idx), np.array(val)


class FakeSparseModel:
    def __init__(self):
        self.calls = []

    def embed(self, texts, **kw):
        self.calls.append(("embed", list(texts)))
        return iter([Sparse([1, 5], [0.5, 2.0]) for _ in texts])

    def query_embed(self, texts):
        self.calls.append(("query", list(texts)))
        return iter([Sparse([7], [1.0]) for _ in texts])


def test_fastembed_sparse_converts_to_lists():
    fake = FakeSparseModel()
    e = FastembedSparse("prithivida/Splade_PP_en_v1", model=fake)
    (d,) = e.embed_documents(["a"])
    q = e.embed_query("b")
    assert d.indices == [1, 5] and all(type(i) is int for i in d.indices)
    assert d.values == [0.5, 2.0] and all(type(v) is float for v in d.values)
    assert q.indices == [7]
    assert fake.calls == [("embed", ["a"]), ("query", ["b"])]


def _ollama(handler):
    return OllamaDense("m", doc_prefix="d: ", transport=httpx.MockTransport(handler))


def test_ollama_posts_embed_and_normalizes():
    def handler(request):
        assert request.method == "POST" and request.url.path == "/api/embed"
        assert json.loads(request.content) == {"model": "m", "input": ["d: a"], "options": {"num_ctx": 2048}}
        return httpx.Response(200, json={"embeddings": [[3, 4]]})

    assert np.allclose(_ollama(handler).embed_documents(["a"]), [[0.6, 0.8]])


def test_ollama_probe_reports_version_and_digest():
    def handler(request):
        if request.url.path == "/api/version":
            return httpx.Response(200, json={"version": "0.34.4"})
        return httpx.Response(200, json={"models": [{"name": "m:latest", "digest": "abc123"}]})

    assert _ollama(handler).probe() == {"ollama": "0.34.4", "digest": "abc123"}


def test_ollama_down_is_unavailable():
    def handler(request):
        raise httpx.ConnectError("refused")

    with pytest.raises(EmbedderUnavailable, match="localhost:11434"):
        _ollama(handler).probe()


def test_ollama_model_missing_names_pull():
    def handler(request):
        if request.url.path == "/api/version":
            return httpx.Response(200, json={"version": "0.34.4"})
        return httpx.Response(200, json={"models": [{"name": "other:latest", "digest": "x"}]})

    with pytest.raises(EmbedderUnavailable, match="ollama pull m"):
        _ollama(handler).probe()


def _hosted(handler, **kw):
    return OpenAICompatDense("emb", base_url="https://api.example/v1", key_env="OPENROUTER_API_KEY", transport=httpx.MockTransport(handler), sleep=kw.pop("sleep", lambda s: None), **kw)


def test_hosted_without_key_is_unavailable(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    with pytest.raises(EmbedderUnavailable, match="OPENROUTER_API_KEY is not set"):
        _hosted(lambda r: httpx.Response(200))


def test_hosted_key_never_leaks(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test-SECRET")
    seen = []

    def handler(request):
        seen.append(request.headers["authorization"])
        return httpx.Response(401, json={"error": "bad key"})

    e = _hosted(handler)
    with pytest.raises(RuntimeError) as info:
        e.embed_query("x")
    assert seen == ["Bearer sk-test-SECRET"]
    for text in (str(info.value), repr(info.value), repr(e)):
        assert "SECRET" not in text
    assert "401" in str(info.value)


def test_hosted_retries_then_orders_by_index(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    answers = [httpx.Response(429), httpx.Response(503), httpx.Response(200, json={"data": [{"index": 1, "embedding": [0, 2]}, {"index": 0, "embedding": [2, 0]}]})]
    sleeps = []
    e = _hosted(lambda r: answers.pop(0), sleep=sleeps.append)
    assert np.allclose(e.embed_documents(["a", "b"]), [[1, 0], [0, 1]])
    assert len(sleeps) == 2 and sleeps[0] < sleeps[1]


def test_hosted_gives_up_after_five_failures(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    e = _hosted(lambda r: httpx.Response(503))
    with pytest.raises(RuntimeError, match="503"):
        e.embed_query("x")


def test_hosted_token_guard(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    sent = []
    e = _hosted(lambda r: sent.append(r) or httpx.Response(200), max_tokens=10)
    with pytest.raises(RuntimeError, match="10"):
        e.embed_documents(["x" * 100])
    assert sent == []


def test_colbert_adapter_returns_float32_matrices():
    from evals.embedders import FastembedColbert

    class Fake:
        def embed(self, texts, **kw):
            return iter([np.ones((len(t), 3)) for t in texts])

        def query_embed(self, texts):
            return iter([np.ones((2, 3)) for _ in texts])

    e = FastembedColbert("m", model=Fake())
    docs = e.embed_documents(["ab", "abc"])
    assert [d.shape for d in docs] == [(2, 3), (3, 3)] and docs[0].dtype == np.float32
    assert e.embed_query("q").shape == (2, 3)


def test_cross_encoder_adapter_scores_in_input_order():
    from evals.embedders import FastembedCrossEncoder

    class Fake:
        def rerank(self, query, documents):
            return iter([float(len(d)) for d in documents])

    assert FastembedCrossEncoder("m", model=Fake()).score("q", ["a", "abc"]) == [1.0, 3.0]


def test_ollama_unload_frees_the_gpu():
    sent = []

    def handler(request):
        sent.append(json.loads(request.content))
        return httpx.Response(200, json={"embeddings": []})

    _ollama(handler).unload()
    assert sent == [{"model": "m", "input": [], "keep_alive": 0}]


def test_fastembed_embeds_in_small_batches():
    seen = []

    class Fake:
        def embed(self, texts, batch_size=256, **kw):
            seen.append(batch_size)
            return iter([np.ones(2) for _ in texts])

    FastembedDense("m", model=Fake()).embed_documents(["a"])
    assert seen == [16]


def test_hosted_error_names_the_providers_reason_without_the_key(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test-SECRET")

    def handler(request):
        return httpx.Response(422, json={"error": {"message": "input rejected by content safety screening sk-test-SECRET", "code": 422}})

    with pytest.raises(RuntimeError) as info:
        _hosted(handler).embed_documents(["a"])
    assert "content safety screening" in str(info.value) and "SECRET" not in str(info.value)
