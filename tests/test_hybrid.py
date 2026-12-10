"""Hybrid retriever: BM25 plus dense with RRF, a background model load and BM25 fallback."""

import threading
import time

import numpy as np

from rag.bm25 import BM25Index
from rag.dense import DenseIndex
from rag.embed import DIM
from rag.hybrid import HybridRetriever
from rag.types import Chunk

TEXTS = {
    "cors": "CORSMiddleware lets browsers call the API from allowed origins",
    "path": "Path parameters are declared in the route string",
    "bg": "BackgroundTasks run work after the response is sent",
}
PROJECTS = {"cors": "fastapi", "path": "fastapi", "bg": "other"}
TOPIC_AXIS = {"cors": 0, "path": 1, "bg": 2}
CHUNKS = [Chunk(name, PROJECTS[name], f"{name}.md", ("H",), name, "u", text) for name, text in TEXTS.items()]


def _axis(i, weight=1.0):
    v = np.zeros(DIM, dtype=np.float32)
    v[i] = weight
    v[10] = np.sqrt(max(0.0, 1 - weight**2))
    return v


class FakeEmbedder:
    """Queries mentioning 'website' mean CORS; 'later' means background tasks; else weak."""

    def __init__(self, fail_queries=0):
        self.fail_queries = fail_queries

    def embed_query(self, text):
        if self.fail_queries:
            self.fail_queries -= 1
            raise RuntimeError("onnx failed")
        if "website" in text:
            return _axis(0)
        if "later" in text:
            return _axis(2)
        return _axis(5)  # unlike every chunk: cosine 0

    def embed_documents(self, texts):
        # parity probe: index_text of chunk 0 must map to row 0
        return np.stack([_axis(0) for _ in texts])


def _dense():
    return DenseIndex(np.stack([_axis(TOPIC_AXIS[c.id]) for c in CHUNKS]), CHUNKS)


def _ready(retriever, timeout=5.0):
    deadline = time.time() + timeout
    while retriever.status()["retrieval"] != "hybrid" and retriever.status().get("dense") == "loading":
        assert time.time() < deadline
        time.sleep(0.01)


def _hybrid(embedder=None, loader=None, **kw):
    r = HybridRetriever(BM25Index.build(CHUNKS), _dense(), loader or (lambda: embedder or FakeEmbedder()), **kw)
    r.start()
    _ready(r)
    return r


def test_falls_back_to_bm25_while_loading():
    gate = threading.Event()

    def slow():
        gate.wait(5)
        return FakeEmbedder()

    bm25 = BM25Index.build(CHUNKS)
    r = HybridRetriever(bm25, _dense(), slow)
    r.start()
    try:
        started = time.perf_counter()
        hits = r.search("CORSMiddleware origins", 2)
        assert time.perf_counter() - started < 1.0
        assert [h.chunk.id for h in hits] == [h.chunk.id for h in bm25.search("CORSMiddleware origins", 2)]
        assert r.status() == {"retrieval": "bm25", "dense": "loading", "reason": "embedding model loading"}
    finally:
        gate.set()


def test_uses_fusion_when_ready():
    r = _hybrid()
    assert r.status() == {"retrieval": "hybrid"}
    # "website" shares no word with the CORS chunk; only dense finds it.
    hits = r.search("my website calls the route string", 3)
    assert "cors" in [h.chunk.id for h in hits]


def test_load_failure_keeps_bm25_and_reports_reason():
    def broken():
        raise RuntimeError("no model")

    r = _hybrid(loader=broken)
    status = r.status()
    assert status["retrieval"] == "bm25" and status["dense"] == "off"
    assert status["reason"] == "RuntimeError"
    assert [h.chunk.id for h in r.search("Path parameters", 1)] == ["path"]


def test_model_parity_mismatch_turns_dense_off():
    class Drifted(FakeEmbedder):
        def embed_documents(self, texts):
            return np.stack([_axis(7) for _ in texts])

    r = _hybrid(embedder=Drifted())
    status = r.status()
    assert status["dense"] == "off"
    assert "differs from committed vectors" in status["reason"]


def test_nonsense_query_returns_nothing():
    r = _hybrid(min_dense_score=0.5)
    assert r.search("asdf qwer zxcv", 3) == []


def test_dense_alone_used_when_confident():
    r = _hybrid(min_dense_score=0.5)
    assert [h.chunk.id for h in r.search("my website", 1)] == ["cors"]


def test_low_cosine_dense_hits_still_fuse_when_bm25_matches():
    r = _hybrid(min_dense_score=0.99)
    hits = r.search("route string later", 3)
    assert "bg" in [h.chunk.id for h in hits]  # dense-only hit (cosine 1.0 here) fused with BM25's
    weak = r.search("Path parameters", 3)  # dense query vector is unlike every chunk (cosine 0)
    assert [h.chunk.id for h in weak][0] == "path"
    assert len(weak) == 3  # zero-cosine dense candidates still fused, not filtered


def test_query_embedding_error_falls_back_to_bm25():
    r = _hybrid(embedder=FakeEmbedder(fail_queries=1))
    assert [h.chunk.id for h in r.search("Path parameters", 1)] == ["path"]
    assert r.status()["retrieval"] == "hybrid"


def test_project_filter_passes_through():
    r = _hybrid()
    hits = r.search("my website runs work later via the route string", 3, project="fastapi")
    assert hits and all(h.chunk.project == "fastapi" for h in hits)


def test_without_dense_vectors_status_is_off():
    r = HybridRetriever(BM25Index.build(CHUNKS), None, FakeEmbedder)
    r.start()
    assert r.status()["dense"] == "off"
    assert len(r) == 3


def test_query_with_no_searchable_words_returns_nothing():
    class Eager(FakeEmbedder):
        def embed_query(self, text):
            return _axis(0)  # every query looks confident

    r = _hybrid(embedder=Eager(), min_dense_score=0.5)
    assert r.search("how?", 3) == []
    assert r.search("q", 3) == []


def test_repeated_query_embedding_failures_show_in_status():
    r = _hybrid(embedder=FakeEmbedder(fail_queries=2))
    r.search("Path parameters", 1)
    r.search("Path parameters", 1)
    assert r.status() == {"retrieval": "hybrid", "query_embed_failures": "2"}


def test_default_min_dense_score_matches_settings():
    import inspect

    from rag.config import Settings

    default = inspect.signature(HybridRetriever).parameters["min_dense_score"].default
    assert default == Settings().min_dense_score


def test_dense_search_failure_falls_back_to_bm25():
    class Broken(DenseIndex):
        def search(self, query_vector, k, project=None):
            raise ConnectionError("vector store down")

    vecs = np.stack([_axis(TOPIC_AXIS[c.id]) for c in CHUNKS])
    bm25 = BM25Index.build(CHUNKS)
    r = HybridRetriever(bm25, Broken(vecs, CHUNKS), lambda: FakeEmbedder())
    r.load()
    assert [h.chunk.id for h in r.search("CORSMiddleware origins", 2)] == [h.chunk.id for h in bm25.search("CORSMiddleware origins", 2)]
    assert r.status()["query_embed_failures"] == "1"


# --- dense alone (P1e part 3: served from Qdrant Cloud, BM25 only as fallback) -----------


def _dense_mode(**kw):
    return _hybrid(fuse=False, **kw)


def test_status_reports_dense_mode():
    assert _dense_mode().status() == {"retrieval": "dense"}


def test_dense_mode_returns_semantic_order():
    r = _dense_mode(min_dense_score=0.5)
    # BM25 would rank "path" first for "route string"; dense alone follows the vector only
    assert [h.chunk.id for h in r.search("route string later", 2)][0] == "bg"


def test_dense_mode_below_threshold_falls_back_to_bm25():
    r = _dense_mode(min_dense_score=0.5)
    assert [h.chunk.id for h in r.search("Path parameters", 1)] == ["path"]  # dense cosine 0


def test_dense_mode_nothing_matches_returns_empty():
    assert _dense_mode(min_dense_score=0.5).search("asdf qwer zxcv", 3) == []


def test_dense_mode_no_searchable_words_returns_empty():
    assert _dense_mode().search("how?", 3) == []


def test_dense_mode_query_failure_answers_with_bm25_and_counts():
    r = _dense_mode(embedder=FakeEmbedder(fail_queries=1))
    assert [h.chunk.id for h in r.search("Path parameters", 1)] == ["path"]
    assert r.status() == {"retrieval": "dense", "query_embed_failures": "1"}


def test_store_opened_in_background():
    opened = []

    def opener():
        opened.append(threading.current_thread().name)
        return _dense()

    r = HybridRetriever(BM25Index.build(CHUNKS), opener, lambda: FakeEmbedder(), fuse=False)
    assert r.status()["dense"] == "loading"
    r.start()
    _ready(r)
    assert r.status() == {"retrieval": "dense"} and opened == ["embedder-load"]


def test_store_open_failure_leaves_bm25():
    from rag.dense import DenseUnavailable

    def opener():
        raise DenseUnavailable("QDRANT_URL is not set")

    r = HybridRetriever(BM25Index.build(CHUNKS), opener, lambda: FakeEmbedder(), fuse=False)
    r.start()
    _ready(r)
    status = r.status()
    assert status["retrieval"] == "bm25" and "QDRANT_URL is not set" in status["reason"]
    assert [h.chunk.id for h in r.search("Path parameters", 1)] == ["path"]


SECRET = "api-key=SECRET123 https://cluster.example my website question"


def test_a_load_error_message_reaches_neither_the_status_nor_the_log(caplog):
    class Refused(Exception):
        status_code = 403

    def broken():
        raise Refused(SECRET)

    r = HybridRetriever(BM25Index.build(CHUNKS), _dense(), broken)
    r.load()
    assert r.status()["reason"] == "Refused status=403"
    assert "SECRET123" not in caplog.text and "Refused status=403" in caplog.text


def test_a_query_error_message_is_not_logged(caplog):
    class Leaky(FakeEmbedder):
        def embed_query(self, text):
            raise RuntimeError(SECRET)

    r = _hybrid(Leaky())
    r.search("my website question", 1)
    assert "RuntimeError" in caplog.text and "SECRET123" not in caplog.text and "website" not in caplog.text
