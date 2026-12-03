"""Dense index over committed vectors (small fake vectors here)."""

import json

import numpy as np
import pytest

from rag.build_vectors import write_vectors
from rag.dense import DenseIndex, DenseUnavailable
from rag.embed import DIM, MODEL_NAME
from rag.types import Chunk


def _chunks(projects=("a", "a", "b", "b", "b")):
    return [Chunk(f"c{i}", p, f"s{i}.md", ("H",), "h", "u", f"t{i}") for i, p in enumerate(projects)]


def _unit(*weights):
    v = np.zeros(DIM, dtype=np.float32)
    v[: len(weights)] = weights
    return v / np.linalg.norm(v)


def _index(tmp_path, chunks=None, rows=None):
    chunks = chunks or _chunks()
    rows = rows if rows is not None else np.stack([_unit(1, i) for i in range(len(chunks))])
    write_vectors(tmp_path, rows, chunks, MODEL_NAME, "0.9.1")
    return DenseIndex.load(tmp_path, chunks), chunks


def test_search_orders_by_cosine_and_ranks_from_one(tmp_path):
    index, chunks = _index(tmp_path)
    hits = index.search(_unit(1, 0), k=3)
    assert [h.chunk.id for h in hits] == ["c0", "c1", "c2"]
    assert [h.rank for h in hits] == [1, 2, 3]
    assert hits[0].score == pytest.approx(1.0, abs=1e-5)
    assert hits[0].score >= hits[1].score >= hits[2].score


def test_project_filter_applies_before_truncation(tmp_path):
    index, _ = _index(tmp_path, chunks=_chunks(("b", "b", "b", "a", "a")))
    hits = index.search(_unit(1, 0), k=2, project="a")
    assert [h.chunk.id for h in hits] == ["c3", "c4"]


def test_vector_returns_row(tmp_path):
    index, _ = _index(tmp_path)
    assert np.allclose(index.vector(2), _unit(1, 2))


@pytest.mark.parametrize("field", ["count", "chunks_digest", "model", "dim", "missing"])
def test_load_rejects_mismatched_artifact(tmp_path, field):
    chunks = _chunks()
    write_vectors(tmp_path, np.stack([_unit(1, i) for i in range(5)]), chunks, MODEL_NAME, "0.9.1")
    meta_path = tmp_path / "meta.json"
    meta = json.loads(meta_path.read_text())
    if field == "missing":
        (tmp_path / "vectors.npy").unlink()
    elif field == "count":
        chunks = chunks[:4]
    else:
        meta[field] = {"chunks_digest": "0" * 64, "model": "other/model", "dim": 768}[field]
        meta_path.write_text(json.dumps(meta))
    with pytest.raises(DenseUnavailable, match="missing" if field == "missing" else field):
        DenseIndex.load(tmp_path, chunks)


def test_damaged_artifacts_raise_dense_unavailable(tmp_path):
    chunks = [Chunk(f"c{i}", "p", "s.md", ("H",), "a", "u", f"t{i}") for i in range(2)]
    write_vectors(tmp_path, np.eye(2, DIM, dtype=np.float32), chunks, MODEL_NAME, "0.9.1")
    (tmp_path / "vectors.npy").write_bytes(b"")
    with pytest.raises(DenseUnavailable):
        DenseIndex.load(tmp_path, chunks)
    write_vectors(tmp_path, np.eye(2, DIM, dtype=np.float32), chunks, MODEL_NAME, "0.9.1")
    (tmp_path / "meta.json").write_text(json.dumps([]), encoding="utf-8")
    with pytest.raises(DenseUnavailable):
        DenseIndex.load(tmp_path, chunks)
