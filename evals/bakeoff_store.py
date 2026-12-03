"""One in-memory Qdrant collection holding every bake-off candidate as a named vector
(spec: "one named dense vector per candidate model and one named sparse vector per sparse
candidate, so the bake-off searches the same points with different models").

Vector names: `d_<name>` dense (cosine), `s_<name>` sparse (IDF modifier when asked),
`c_<name>` ColBERT multivectors (MaxSim). Qdrant forbids ':' in names. Fusion follows the
served convention from P1e part 1: sparse prefetch first, `Rrf(k=rrf_k + 1)`.
"""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

import numpy as np

from rag.qdrant_store import Hit, _chunk
from rag.types import Chunk

COLLECTION = "bakeoff"
BATCH = 128


def _hits(points: list[Any]) -> list[Hit]:
    return [Hit(chunk=_chunk(p.payload), score=float(p.score), rank=n) for n, p in enumerate(points, start=1)]


class BakeoffStore:
    def __init__(self, client: Any, chunks: list[Chunk]) -> None:
        self._client, self._chunks = client, chunks
        self._ids = {c.id: i for i, c in enumerate(chunks)}

    @classmethod
    def build(
        cls,
        chunks: list[Chunk],
        *,
        dense: dict[str, np.ndarray],
        sparse: dict[str, tuple[list, bool]] | None = None,
        colbert: dict[str, list[np.ndarray]] | None = None,
        client: Any = None,
    ) -> BakeoffStore:
        from qdrant_client import QdrantClient
        from qdrant_client import models as m

        sparse, colbert = sparse or {}, colbert or {}
        n = len(chunks)
        named: dict[str, Any] = {}
        for name, rows in dense.items():
            named[f"d_{name}"] = np.asarray(rows, dtype=np.float32)
        for name, (rows, _) in sparse.items():
            named[f"s_{name}"] = rows
        for name, rows in colbert.items():
            named[f"c_{name}"] = rows
        for key, rows in named.items():
            if len(rows) != n:
                raise ValueError(f"{key}: {len(rows)} rows for {n} chunks")
        client = client or QdrantClient(":memory:")
        vectors_config = {f"d_{k}": m.VectorParams(size=named[f"d_{k}"].shape[1], distance=m.Distance.COSINE) for k in dense}
        vectors_config.update(
            {
                f"c_{k}": m.VectorParams(size=int(np.asarray(v[0]).shape[1]), distance=m.Distance.COSINE, multivector_config=m.MultiVectorConfig(comparator=m.MultiVectorComparator.MAX_SIM))
                for k, v in colbert.items()
            }
        )
        sparse_config = {f"s_{k}": m.SparseVectorParams(modifier=m.Modifier.IDF if idf else None) for k, (_, idf) in sparse.items()}
        client.create_collection(COLLECTION, vectors_config=vectors_config, sparse_vectors_config=sparse_config or None)
        for start in range(0, n, BATCH):
            points = []
            for i in range(start, min(start + BATCH, n)):
                vec: dict[str, Any] = {}
                for key, rows in named.items():
                    row = rows[i]
                    if key.startswith("d_"):
                        vec[key] = row.tolist()
                    elif key.startswith("c_"):
                        vec[key] = np.asarray(row, dtype=np.float32).tolist()
                    else:
                        vec[key] = row
                points.append(m.PointStruct(id=i, vector=vec, payload=asdict(chunks[i])))
            client.upsert(COLLECTION, points)
        return cls(client, chunks)

    def dense(self, name: str, qvec: np.ndarray, k: int) -> list[Hit]:
        pts = self._client.query_points(COLLECTION, query=np.asarray(qvec, dtype=np.float32).tolist(), using=f"d_{name}", limit=k, with_payload=True).points
        return _hits(pts)

    def sparse(self, name: str, qsparse: Any, k: int) -> list[Hit]:
        if not qsparse.indices:
            return []
        return _hits(self._client.query_points(COLLECTION, query=qsparse, using=f"s_{name}", limit=k, with_payload=True).points)

    def fused(self, dense_name: str, qvec: np.ndarray, sparse_name: str, qsparse: Any, k: int, *, candidates: int = 20, rrf_k: int = 60) -> list[Hit]:
        from qdrant_client import models as m

        depth = max(k, candidates)
        prefetch = [m.Prefetch(query=np.asarray(qvec, dtype=np.float32).tolist(), using=f"d_{dense_name}", limit=depth)]
        if qsparse.indices:
            prefetch.insert(0, m.Prefetch(query=qsparse, using=f"s_{sparse_name}", limit=depth))
        pts = self._client.query_points(COLLECTION, prefetch=prefetch, query=m.RrfQuery(rrf=m.Rrf(k=rrf_k + 1)), limit=k, with_payload=True).points
        return _hits(pts)

    def rerank(self, name: str, qmulti: np.ndarray, candidates: list[Hit], k: int) -> list[Hit]:
        """ColBERT MaxSim over the given candidates only (any fusion, including bm25s + RRF)."""
        from qdrant_client import models as m

        ids = [self._ids[h.chunk.id] for h in candidates]
        if not ids:
            return []
        where = m.Filter(must=[m.HasIdCondition(has_id=ids)])
        pts = self._client.query_points(COLLECTION, query=np.asarray(qmulti, dtype=np.float32).tolist(), using=f"c_{name}", query_filter=where, limit=min(k, len(ids)), with_payload=True).points
        return _hits(pts)

    def view(self, dense_name: str) -> _DenseView:
        return _DenseView(self, dense_name)

    def __len__(self) -> int:
        return len(self._chunks)


class _DenseView:
    """The `DenseIndex` shape (`search`, `vector`, `chunk`, `len`) over one named vector, so
    `HybridRetriever` runs on any candidate."""

    def __init__(self, store: BakeoffStore, name: str) -> None:
        self._store, self._name = store, name

    def __len__(self) -> int:
        return len(self._store)

    def chunk(self, i: int) -> Chunk:
        return self._store._chunks[i]

    def vector(self, i: int) -> np.ndarray:
        (p,) = self._store._client.retrieve(COLLECTION, [i], with_vectors=[f"d_{self._name}"])
        return np.asarray(p.vector[f"d_{self._name}"], dtype=np.float32)

    def search(self, query_vector: np.ndarray, k: int, project: str | None = None) -> list[Hit]:
        hits = self._store.dense(self._name, query_vector, k if project is None else len(self._store))
        if project is not None:
            hits = [h for h in hits if h.chunk.project == project][:k]
            hits = [Hit(chunk=h.chunk, score=h.score, rank=n) for n, h in enumerate(hits, start=1)]
        return hits
