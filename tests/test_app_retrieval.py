"""The backend's retriever (P1e part 3): dense alone from Qdrant, BM25 as the fallback."""

import logging

import numpy as np
import pytest

import backend.app as app_module
from rag.bm25 import BM25Index
from rag.config import Settings
from rag.dense import DenseIndex
from test_hybrid import CHUNKS, TOPIC_AXIS, FakeEmbedder, _axis, _ready

VECTORS = np.stack([_axis(TOPIC_AXIS[c.id]) for c in CHUNKS])


@pytest.fixture
def qdrant_folder(tmp_path, monkeypatch):
    from rag.qdrant_store import QdrantIndex, open_client

    folder = tmp_path / "q"
    client = open_client(Settings(qdrant_path=str(folder)))
    QdrantIndex.build(client, CHUNKS, VECTORS)
    client.close()  # a local folder allows one client: the app opens its own
    monkeypatch.setattr(DenseIndex, "load", classmethod(lambda cls, d, chunks: DenseIndex(VECTORS, list(chunks))))
    return folder


def _settings(**kw):
    return Settings(min_dense_score=0.5, **kw)


def test_dense_mode_serves_from_qdrant(qdrant_folder):
    s = _settings(retrieval="dense", qdrant_path=str(qdrant_folder), qdrant_path_explicit=True)
    r = app_module._retriever(s, BM25Index.build(CHUNKS), load_embedder=FakeEmbedder)
    _ready(r)  # _retriever starts the background open; a second opener would hit the folder lock
    assert r.status() == {"retrieval": "dense"}
    assert [h.chunk.id for h in r.search("my website", 1)] == ["cors"]


def test_hybrid_mode_also_reads_qdrant(qdrant_folder):
    s = _settings(retrieval="hybrid", qdrant_path=str(qdrant_folder), qdrant_path_explicit=True)
    r = app_module._retriever(s, BM25Index.build(CHUNKS), load_embedder=FakeEmbedder)
    _ready(r)  # _retriever starts the background open; a second opener would hit the folder lock
    assert r.status() == {"retrieval": "hybrid"}


def test_without_qdrant_configured_bm25_serves(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # the default local folder must never be created
    r = app_module._retriever(_settings(retrieval="dense"), BM25Index.build(CHUNKS), load_embedder=FakeEmbedder)
    _ready(r)  # _retriever starts the background open; a second opener would hit the folder lock
    status = r.status()
    assert status["retrieval"] == "bm25" and "QDRANT_URL is not set" in status["reason"]
    assert not (tmp_path / ".qdrant").exists()


def test_retrieval_time_is_logged_without_the_question(qdrant_folder, caplog):
    s = _settings(retrieval="dense", qdrant_path=str(qdrant_folder), qdrant_path_explicit=True)
    r = app_module._retriever(s, BM25Index.build(CHUNKS), load_embedder=FakeEmbedder)
    _ready(r)  # _retriever starts the background open; a second opener would hit the folder lock
    with caplog.at_level(logging.INFO, logger="rag.hybrid"):
        r.search("my website secret question", 1)
    lines = [rec.getMessage() for rec in caplog.records if "retrieval" in rec.getMessage()]
    assert lines and "ms" in lines[-1] and "secret" not in " ".join(lines)
