"""Sparse BM25 vectors from fastembed's `Qdrant/bm25` (D17 sparse candidate).

Qdrant applies the IDF itself (the collection's sparse vector uses the IDF modifier), so
documents carry term-frequency weights and queries carry 1.0 per term (`query_embed`).
"""

from __future__ import annotations

from typing import Any

SPARSE_MODEL = "Qdrant/bm25"


def _vector(embedding: Any) -> Any:
    from qdrant_client import models

    return models.SparseVector(indices=[int(i) for i in embedding.indices], values=[float(v) for v in embedding.values])


class SparseEmbedder:
    def __init__(self, model: Any | None = None, *, cache_dir: str | None = None, threads: int | None = 1) -> None:
        if model is None:
            import fastembed

            model = fastembed.SparseTextEmbedding(SPARSE_MODEL, cache_dir=cache_dir, threads=threads)
        self._model = model

    def embed_documents(self, texts: list[str]) -> list[Any]:
        return [_vector(e) for e in self._model.embed(list(texts))]

    def embed_query(self, text: str) -> Any:
        (embedding,) = list(self._model.query_embed([text]))
        return _vector(embedding)
