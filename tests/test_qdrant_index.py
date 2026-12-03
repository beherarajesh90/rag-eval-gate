"""Build command and parity on the committed vectors (in-process Qdrant, no model)."""

from pathlib import Path

import numpy as np
import pytest

import rag.qdrant_store as qs
from rag.build_chunks import read_chunks
from rag.dense import DenseIndex
from rag.qdrant_index import main
from test_qdrant_store import FakeSparse, _same_ranking

ROOT = Path(__file__).resolve().parents[1]
CHUNKS = read_chunks(ROOT / "data" / "chunks.jsonl")
DENSE = DenseIndex.load(ROOT / "data" / "dense", CHUNKS)


@pytest.fixture
def client():
    from qdrant_client import QdrantClient

    c = QdrantClient(":memory:")
    yield c
    c.close()


def test_build_then_exists_then_recreate(client, capsys, monkeypatch):
    monkeypatch.chdir(ROOT)
    name = qs.collection_name(CHUNKS)
    assert main([], client=client, sparse_embedder=FakeSparse()) == 0
    assert f"{name}: {len(CHUNKS)} points" in capsys.readouterr().out
    assert client.count(name).count == len(CHUNKS)
    assert main([], client=client, sparse_embedder=FakeSparse()) == 0
    assert "exists" in capsys.readouterr().out and client.count(name).count == len(CHUNKS)
    assert main(["--recreate"], client=client, sparse_embedder=FakeSparse()) == 0
    assert f"{name}: {len(CHUNKS)} points" in capsys.readouterr().out
    client.get_collection(name)  # the injected client stays open


def test_locked_local_store_is_one_line(tmp_path, capsys, monkeypatch):
    from qdrant_client import QdrantClient

    monkeypatch.chdir(ROOT)
    monkeypatch.setenv("QDRANT_PATH", str(tmp_path / "q"))
    monkeypatch.delenv("QDRANT_URL", raising=False)
    holder = QdrantClient(path=str(tmp_path / "q"))
    try:
        assert main([], sparse_embedder=FakeSparse()) == 1
        err = capsys.readouterr().err
        assert "already accessed" in err and "Traceback" not in err
    finally:
        holder.close()


def test_qdrant_search_equals_numpy_on_committed_vectors(client):
    vectors = np.stack([DENSE.vector(i) for i in range(len(DENSE))])
    index = qs.QdrantIndex.build(client, CHUNKS, vectors)
    for row in range(0, len(CHUNKS), len(CHUNKS) // 50)[:50]:
        _same_ranking(index.search(vectors[row], 10), DENSE.search(vectors[row], 10))
