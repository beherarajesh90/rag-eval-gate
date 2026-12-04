"""Qdrant as the vector store (D17).

The same qdrant-client code runs in-process (a local folder or ":memory:", no server) and
against Qdrant Cloud or a Qdrant server; `Settings` picks which. Needs the `qdrant`
extra: pip install -c constraints.txt -e ".[qdrant]".
"""

from __future__ import annotations

from typing import Any
from urllib.parse import urlparse

from rag.config import Settings


def _client_class() -> Any:
    try:
        from qdrant_client import QdrantClient
    except ImportError as e:
        raise RuntimeError('qdrant-client is not installed: pip install -c constraints.txt -e ".[qdrant]"') from e
    return QdrantClient


UPLOAD_TIMEOUT = 60  # seconds: uploads send 256-point batches; serving keeps settings.qdrant_timeout


def open_client(settings: Settings, timeout: int | None = None) -> Any:
    """Qdrant Cloud or a server when QDRANT_URL is set, else the local folder (or ":memory:").
    A local folder takes a single-process lock; a second opener gets qdrant-client's
    RuntimeError ("... already accessed by another instance of Qdrant client")."""
    client_class = _client_class()
    if settings.qdrant_url:
        return client_class(url=settings.qdrant_url, api_key=settings.qdrant_api_key or None, timeout=timeout or settings.qdrant_timeout)
    if settings.qdrant_path == ":memory:":
        return client_class(":memory:")
    return client_class(path=settings.qdrant_path)


def describe_target(settings: Settings) -> str:
    """Where the vectors live, for messages. Never includes the API key."""
    if settings.qdrant_url:
        return f"Qdrant at {urlparse(settings.qdrant_url).hostname or settings.qdrant_url}"
    return f"local {settings.qdrant_path}"


# --- QdrantIndex: a drop-in for rag.dense.DenseIndex --------------------------------------

import uuid  # noqa: E402
import warnings  # noqa: E402
from dataclasses import asdict  # noqa: E402

import numpy as np  # noqa: E402

from rag.build_chunks import chunk_digest  # noqa: E402
from rag.dense import DenseUnavailable  # noqa: E402
from rag.hybrid import PARITY_MIN  # noqa: E402
from rag.types import Chunk, Hit  # noqa: E402

DENSE = "bge-small"
SPARSE = "bm25"
BATCH = 256


def collection_name(chunks: list[Chunk]) -> str:
    """One collection per corpus build: a changed corpus never reads an old collection."""
    return "fastapi-" + chunk_digest(chunks)[:12]


def _models() -> Any:
    _client_class()  # clear message when the extra is missing
    from qdrant_client import models

    return models


def _chunk(payload: dict) -> Chunk:
    data = dict(payload)
    data["heading_path"] = tuple(data["heading_path"])
    return Chunk(**data)


def _project_filter(project: str | None) -> Any:
    if project is None:
        return None
    m = _models()
    return m.Filter(must=[m.FieldCondition(key="project", match=m.MatchValue(value=project))])


def _projects_filter(projects: set[str]) -> Any:
    m = _models()
    return m.Filter(must=[m.FieldCondition(key="project", match=m.MatchAny(any=sorted(projects)))])


class QdrantIndex:
    """Benchmark chunks are points 0..n-1 (chunk order). Uploads share the collection
    under uuid5 ids and their own `project`; every search can filter by project."""

    def __init__(self, client: Any, name: str, chunks: list[Chunk]) -> None:
        self._client, self._name, self._n = client, name, len(chunks)

    @property
    def name(self) -> str:
        return self._name

    @property
    def client(self) -> Any:
        return self._client

    @classmethod
    def build(cls, client: Any, chunks: list[Chunk], vectors: np.ndarray, *, sparse: list | None = None, recreate: bool = False) -> QdrantIndex:
        m = _models()
        name = collection_name(chunks)
        if len(vectors) != len(chunks) or (sparse is not None and len(sparse) != len(chunks)):
            raise ValueError(f"{len(chunks)} chunks but {len(vectors)} vectors and {None if sparse is None else len(sparse)} sparse vectors")
        if client.collection_exists(name):
            if not recreate:
                raise FileExistsError(f"collection {name} exists; pass recreate to replace it")
            client.delete_collection(name)
        client.create_collection(
            name,
            vectors_config={DENSE: m.VectorParams(size=int(np.asarray(vectors).shape[1]), distance=m.Distance.COSINE)},
            sparse_vectors_config={SPARSE: m.SparseVectorParams(modifier=m.Modifier.IDF)},
        )
        with warnings.catch_warnings():  # local mode ignores payload indexes and warns; servers need it
            warnings.simplefilter("ignore", UserWarning)
            client.create_payload_index(name, "project", m.PayloadSchemaType.KEYWORD)
        index = cls(client, name, chunks)
        index._write(list(range(len(chunks))), chunks, vectors, sparse)
        return index

    @classmethod
    def open(cls, client: Any, chunks: list[Chunk], vectors: np.ndarray) -> QdrantIndex:
        """Refuse a collection that is missing, holds a different number of benchmark
        points, or whose point 0 is not committed row 0 (another model or a bad upload)."""
        name = collection_name(chunks)
        try:
            if not client.collection_exists(name):
                raise DenseUnavailable(f"collection {name} not found; build it with python -m rag.qdrant_index")
            count = client.count(name, count_filter=_projects_filter({c.project for c in chunks}), exact=True).count
            if count != len(chunks):
                raise DenseUnavailable(f"collection {name} count {count} differs from {len(chunks)} chunks")
            index = cls(client, name, chunks)
            if chunks:
                cosine = float(np.dot(index.vector(0), np.asarray(vectors[0], dtype=np.float32)))
                if cosine < PARITY_MIN:
                    raise DenseUnavailable(f"collection {name} fails the parity check (point 0 cosine {cosine:.3f})")
            return index
        except DenseUnavailable:
            raise
        except Exception as e:  # unreachable server, bad key, timeouts: never stop the caller
            raise DenseUnavailable(f"collection {name} unreadable: {type(e).__name__}") from e

    def _write(self, ids: list, chunks: list[Chunk], vectors: np.ndarray, sparse: list | None) -> None:
        m = _models()
        vectors = np.asarray(vectors, dtype=np.float32)
        for start in range(0, len(chunks), BATCH):
            points = []
            for j in range(start, min(start + BATCH, len(chunks))):
                vector: dict[str, Any] = {DENSE: vectors[j].tolist()}
                if sparse is not None:
                    vector[SPARSE] = sparse[j]
                points.append(m.PointStruct(id=ids[j], vector=vector, payload=asdict(chunks[j])))
            self._client.upsert(self._name, points)

    def upsert(self, chunks: list[Chunk], vectors: np.ndarray, sparse: list | None = None) -> None:
        """Add or replace upload chunks; ids come from chunk ids, so re-uploading replaces."""
        self._write([str(uuid.uuid5(uuid.NAMESPACE_URL, c.id)) for c in chunks], chunks, vectors, sparse)

    def delete_project(self, project: str) -> None:
        m = _models()
        self._client.delete(self._name, points_selector=m.FilterSelector(filter=_project_filter(project)))

    def __len__(self) -> int:
        return self._n

    def _point(self, i: int, vectors: bool) -> Any:
        (point,) = self._client.retrieve(self._name, [i], with_payload=True, with_vectors=[DENSE] if vectors else False)
        return point

    def chunk(self, i: int) -> Chunk:
        return _chunk(self._point(i, False).payload)

    def vector(self, i: int) -> np.ndarray:
        return np.asarray(self._point(i, True).vector[DENSE], dtype=np.float32)

    def search(self, query_vector: np.ndarray, k: int, project: str | None = None) -> list[Hit]:
        if k <= 0:
            return []
        result = self._client.query_points(
            self._name,
            query=np.asarray(query_vector, dtype=np.float32).tolist(),
            using=DENSE,
            limit=k,
            query_filter=_project_filter(project),
            with_payload=True,
        )
        return [Hit(chunk=_chunk(p.payload), score=float(p.score), rank=n) for n, p in enumerate(result.points, start=1)]


# --- QdrantHybrid: dense plus sparse, fused inside Qdrant ---------------------------------

from rag.bm25 import index_text, tokenize_query  # noqa: E402
from rag.config import MIN_DENSE_SCORE  # noqa: E402


class QdrantHybrid:
    """Dense prefetch plus `Qdrant/bm25` sparse prefetch, fused with RRF inside Qdrant.

    Qdrant ranks from 0 inside RRF, so `Rrf(k=rrf_k + 1)` scores exactly like
    `rag.fusion.rrf(..., rrf_k)`, and ties go to the earlier prefetch, so sparse comes
    first as lexical does in `HybridRetriever` (verified in local mode). The nonsense gate matches `HybridRetriever`: no
    searchable words gives no results; no lexical match gives results only when the
    dense top cosine reaches `min_dense_score`."""

    def __init__(self, index: QdrantIndex, dense_embedder: Any, sparse_embedder: Any, *, candidates: int = 20, rrf_k: int = 60, min_dense_score: float = MIN_DENSE_SCORE) -> None:
        self._index, self._dense, self._sparse = index, dense_embedder, sparse_embedder
        self._candidates, self._rrf_k, self._min_dense_score = candidates, rrf_k, min_dense_score
        self._ready, self._reason = False, "not loaded"

    def load(self) -> None:
        """Serve only if the query model reproduces point 0 (spec: parity for every runtime)."""
        try:
            probe = np.asarray(self._dense.embed_documents([index_text(self._index.chunk(0))]))[0]
            cosine = float(np.dot(probe, self._index.vector(0)))
            if cosine < PARITY_MIN:
                raise RuntimeError(f"model output differs from the stored vectors (cosine {cosine:.3f})")
        except Exception as e:
            self._ready, self._reason = False, f"{type(e).__name__}: {e}"
            return
        self._ready, self._reason = True, ""

    def status(self) -> dict[str, str]:
        if self._ready:
            return {"retrieval": "qdrant-hybrid"}
        return {"retrieval": "off", "reason": self._reason}

    def __len__(self) -> int:
        return len(self._index)

    def search(self, query: str, k: int, project: str | None = None) -> list[Hit]:
        if not self._ready:
            raise RuntimeError(f"qdrant hybrid not loaded: {self._reason}")
        if not tokenize_query(query):
            return []
        m = _models()
        dense = np.asarray(self._dense.embed_query(query), dtype=np.float32).tolist()
        sparse = self._sparse.embed_query(query)
        where = _project_filter(project)
        depth = max(k, self._candidates)
        fused, dense_top, sparse_top = self._index.client.query_batch_points(
            self._index.name,
            [
                m.QueryRequest(
                    # Sparse first: Qdrant breaks RRF ties by prefetch order, and the served
                    # HybridRetriever fuses rrf([lexical, semantic]).
                    prefetch=[m.Prefetch(query=sparse, using=SPARSE, limit=depth, filter=where), m.Prefetch(query=dense, using=DENSE, limit=depth, filter=where)],
                    query=m.RrfQuery(rrf=m.Rrf(k=self._rrf_k + 1)),
                    filter=where,
                    limit=k,
                    with_payload=True,
                ),
                m.QueryRequest(query=dense, using=DENSE, filter=where, limit=1),
                m.QueryRequest(query=sparse, using=SPARSE, filter=where, limit=1),
            ],
        )
        if not sparse_top.points and (not dense_top.points or dense_top.points[0].score < self._min_dense_score):
            return []
        return [Hit(chunk=_chunk(p.payload), score=float(p.score), rank=n) for n, p in enumerate(fused.points, start=1)]
