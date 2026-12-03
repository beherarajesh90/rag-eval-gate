"""Offline corpus vectors: written with metadata that ties them to the chunks and model."""

from pathlib import Path

import numpy as np
import pytest

from rag.build_chunks import chunk_digest, read_chunks
from rag.build_vectors import read_meta, write_vectors
from rag.embed import DIM, MODEL_NAME
from rag.types import Chunk

REPO = Path(__file__).resolve().parents[1]
DENSE = REPO / "data" / "dense"
CHUNKS = REPO / "data" / "chunks.jsonl"


def _chunks():
    return [Chunk(f"c{i}", "p", "s.md", ("H",), "h", "u", f"text {i}") for i in range(2)]


def test_write_then_read_meta_round_trip(tmp_path):
    vectors = np.eye(2, DIM, dtype=np.float32)
    write_vectors(tmp_path, vectors, _chunks(), MODEL_NAME, "0.9.1")
    meta = read_meta(tmp_path)
    assert meta == {
        "model": MODEL_NAME,
        "fastembed": "0.9.1",
        "dim": DIM,
        "count": 2,
        "chunks_digest": chunk_digest(_chunks()),
    }
    assert np.array_equal(np.load(tmp_path / "vectors.npy"), vectors)


def test_write_rejects_row_count_mismatch(tmp_path):
    with pytest.raises(ValueError):
        write_vectors(tmp_path, np.zeros((3, DIM), dtype=np.float32), _chunks(), MODEL_NAME, "0.9.1")


def test_committed_vectors_match_committed_chunks():
    chunks = read_chunks(CHUNKS)
    meta = read_meta(DENSE)
    assert meta["model"] == MODEL_NAME and meta["dim"] == DIM
    assert meta["count"] == len(chunks)
    assert meta["chunks_digest"] == chunk_digest(chunks)
    vectors = np.load(DENSE / "vectors.npy")
    assert vectors.shape == (len(chunks), DIM) and vectors.dtype == np.float32
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-3)


def test_committed_chunk_ids_are_unique():
    chunks = read_chunks(CHUNKS)
    assert len({c.id for c in chunks}) == len(chunks)


@pytest.mark.model
def test_committed_vectors_match_the_model():
    from rag.bm25 import index_text
    from rag.embed import Embedder

    chunks = read_chunks(CHUNKS)[:3]
    fresh = Embedder().embed_documents([index_text(c) for c in chunks])
    committed = np.load(DENSE / "vectors.npy")[:3]
    assert np.all(np.sum(fresh * committed, axis=1) > 0.999)
