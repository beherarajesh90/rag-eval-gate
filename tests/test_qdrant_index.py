"""Build command and parity on the committed vectors (in-process Qdrant, no model)."""

import os
from pathlib import Path
from unittest import mock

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
    assert main(["--env-file", "missing.env"], client=client, sparse_embedder=FakeSparse()) == 0
    assert f"{name}: {len(CHUNKS)} points" in capsys.readouterr().out
    assert client.count(name).count == len(CHUNKS)
    assert main(["--env-file", "missing.env"], client=client, sparse_embedder=FakeSparse()) == 0
    assert "exists" in capsys.readouterr().out and client.count(name).count == len(CHUNKS)
    assert main(["--env-file", "missing.env", "--recreate"], client=client, sparse_embedder=FakeSparse()) == 0
    assert f"{name}: {len(CHUNKS)} points" in capsys.readouterr().out
    client.get_collection(name)  # the injected client stays open


def test_locked_local_store_is_one_line(tmp_path, capsys, monkeypatch):
    from qdrant_client import QdrantClient

    monkeypatch.chdir(ROOT)
    monkeypatch.setenv("QDRANT_PATH", str(tmp_path / "q"))
    monkeypatch.delenv("QDRANT_URL", raising=False)
    holder = QdrantClient(path=str(tmp_path / "q"))
    try:
        assert main(["--env-file", "missing.env"], sparse_embedder=FakeSparse()) == 1
        err = capsys.readouterr().err
        assert "already accessed" in err and "Traceback" not in err
    finally:
        holder.close()


def test_qdrant_search_equals_numpy_on_committed_vectors(client):
    vectors = np.stack([DENSE.vector(i) for i in range(len(DENSE))])
    index = qs.QdrantIndex.build(client, CHUNKS, vectors)
    for row in range(0, len(CHUNKS), len(CHUNKS) // 50)[:50]:
        _same_ranking(index.search(vectors[row], 10), DENSE.search(vectors[row], 10))


class FlakyClient:
    """Wraps a client; the second upsert raises, like a dropped connection mid-upload."""

    def __init__(self, inner):
        self._inner, self.upserts = inner, 0

    def upsert(self, *a, **kw):
        self.upserts += 1
        if self.upserts == 2:
            raise ConnectionError("network dropped")
        return self._inner.upsert(*a, **kw)

    def __getattr__(self, name):
        return getattr(self._inner, name)


def test_partial_upload_is_not_reported_as_built(client, capsys, monkeypatch, tmp_path):
    monkeypatch.chdir(ROOT)
    env = ["--env-file", str(tmp_path / "none.env")]
    with pytest.raises(ConnectionError):
        main(env, client=FlakyClient(client), sparse_embedder=FakeSparse())
    capsys.readouterr()
    assert main(env, client=client, sparse_embedder=FakeSparse()) == 1
    out = capsys.readouterr()
    assert "--recreate" in out.err and "count" in out.err
    assert main(env + ["--recreate"], client=client, sparse_embedder=FakeSparse()) == 0


def test_env_file_selects_the_target(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(ROOT)
    monkeypatch.delenv("QDRANT_URL", raising=False)
    monkeypatch.delenv("QDRANT_PATH", raising=False)
    env = tmp_path / "x.env"
    env.write_text(f"QDRANT_PATH={(tmp_path / 'store').as_posix()}\n", encoding="utf-8")
    with mock.patch.dict(os.environ):  # load_dotenv sets variables monkeypatch never saw
        assert main(["--env-file", str(env)], sparse_embedder=FakeSparse()) == 0
    assert "store" in capsys.readouterr().out and (tmp_path / "store").is_dir()
