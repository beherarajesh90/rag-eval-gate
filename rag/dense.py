"""Dense retrieval over the committed corpus vectors (`python -m rag.build_vectors`).

1193 vectors of 384 dimensions: a numpy dot product is exact and takes well under a
millisecond, so no approximate-nearest-neighbor library is needed.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from rag.build_chunks import chunk_digest
from rag.build_vectors import read_meta
from rag.embed import DIM, MODEL_NAME
from rag.types import Chunk, Hit


class DenseUnavailable(Exception):
    """The vectors cannot be used with these chunks; the reason names what differs."""


class DenseIndex:
    def __init__(self, vectors: np.ndarray, chunks: list[Chunk]) -> None:
        self._vectors = vectors
        self._chunks = chunks

    @classmethod
    def load(cls, directory: Path, chunks: list[Chunk]) -> DenseIndex:
        try:
            meta = read_meta(directory)
            vectors = np.load(directory / "vectors.npy")
            if not isinstance(meta, dict):
                raise ValueError("meta.json is not an object")
        except Exception as e:  # a damaged artifact must never stop the server
            raise DenseUnavailable(f"vectors missing or unreadable in {directory}: {e}") from e
        expected = {"model": MODEL_NAME, "dim": DIM, "count": len(chunks), "chunks_digest": chunk_digest(chunks)}
        for field, value in expected.items():
            if meta.get(field) != value:
                raise DenseUnavailable(f"{field} differs: vectors have {meta.get(field)!r}, expected {value!r}")
        if vectors.shape != (len(chunks), DIM):
            raise DenseUnavailable(f"vectors shape {vectors.shape} does not match {len(chunks)} x {DIM}")
        return cls(vectors.astype(np.float32, copy=False), list(chunks))

    def __len__(self) -> int:
        return len(self._chunks)

    def vector(self, i: int) -> np.ndarray:
        return self._vectors[i]

    def chunk(self, i: int) -> Chunk:
        return self._chunks[i]

    def search(self, query_vector: np.ndarray, k: int, project: str | None = None) -> list[Hit]:
        """Top-k chunks by cosine (vectors are normalized). The project filter applies
        before truncation; ties keep chunk order."""
        if k <= 0:
            return []
        scores = self._vectors @ np.asarray(query_vector, dtype=np.float32)
        hits: list[Hit] = []
        for i in np.argsort(-scores, kind="stable"):
            chunk = self._chunks[i]
            if project is not None and chunk.project != project:
                continue
            hits.append(Hit(chunk=chunk, score=float(scores[i]), rank=len(hits) + 1))
            if len(hits) == k:
                break
        return hits
