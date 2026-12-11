"""Which documents a caller may search.

Public documents are in the main index. Restricted ones (`data/internal/`, fictional) have an
index of their own, which is only ever searched for a verified member. Keeping them apart,
rather than filtering one shared index, means a public search cannot return them and their
words do not shift any public score.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

from rag.bm25 import BM25Index
from rag.build_chunks import read_chunks
from rag.config import MIN_DENSE_SCORE
from rag.dense import DenseIndex, DenseUnavailable
from rag.fusion import rrf
from rag.hybrid import HybridRetriever
from rag.types import Hit


def _scored(retriever: Any, query: str, k: int, project: str | None = None) -> tuple[list[Hit], bool]:
    if hasattr(retriever, "search_scored"):
        return retriever.search_scored(query, k, project)
    return retriever.search(query, k, project), False


class MemberRetriever:
    """A member's search over the restricted index and the public one.

    When both answer with cosines from the same embedding model, the scores are comparable and
    a restricted passage gets in only if it scores higher than a public one. Otherwise (BM25,
    or fused ranks) the two lists are fused by rank, restricted first so it wins ties."""

    def __init__(self, public: Any, internal: Any, rrf_k: int = 60) -> None:
        self._public, self._internal, self._rrf_k = public, internal, rrf_k

    def search(self, query: str, k: int, project: str | None = None) -> list[Hit]:
        public, public_cosine = _scored(self._public, query, k, project)
        if project is not None:  # asking for one public project narrows the search; it never widens it
            return public
        restricted, restricted_cosine = _scored(self._internal, query, k)
        if not restricted:
            return public
        if public and not (public_cosine and restricted_cosine):
            return rrf([restricted, public], k, self._rrf_k)
        best = sorted(restricted + public, key=lambda h: -h.score)[: max(k, 0)]  # stable: restricted wins ties
        return [replace(hit, rank=n) for n, hit in enumerate(best, start=1)]


def load_internal(directory: Path, load_embedder: Callable[[], Any] | None = None,
                  min_dense_score: float = MIN_DENSE_SCORE) -> HybridRetriever:
    """The retriever over the restricted documents. Without an embedder it is BM25 alone."""
    chunks = read_chunks(directory / "chunks.jsonl")
    dense = None
    if load_embedder is not None:
        try:
            dense = DenseIndex.load(directory / "dense", chunks)
        except DenseUnavailable:
            dense = None
    retriever = HybridRetriever(BM25Index.build(chunks), dense, load_embedder or (lambda: None), fuse=False,
                                min_dense_score=min_dense_score, require_confidence=True)
    retriever.start()
    return retriever
