"""Hybrid retrieval: BM25 plus dense (bge-small) fused with RRF (D15), or dense alone with
BM25 as the fallback (`fuse=False`, the P1e bake-off's choice for serving).

The dense store may be given ready, or as a callable that opens it (Qdrant Cloud: a network
call), which then runs in the same background thread as the model load.

The embedding model loads in a background thread so the server starts at once. Until it
is ready, if it fails, or if it does not reproduce the committed vectors, every query is
answered by BM25 alone and `status()` says why. A query-time embedding error also falls
back to BM25 for that query.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from typing import Any

import numpy as np

from rag.bm25 import BM25Index, index_text, tokenize_query
from rag.config import MIN_DENSE_SCORE
from rag.dense import DenseIndex, DenseUnavailable
from rag.fusion import rrf
from rag.types import Hit

log = logging.getLogger(__name__)

# Minimum cosine between the deployed model's embedding of chunk 0 and its committed row.
PARITY_MIN = 0.99


def _describe(error: Exception) -> str:
    """What to log or show in /health. Only our own messages: a client library's may carry a key,
    a URL or the question, so for those the type and any HTTP status."""
    if isinstance(error, DenseUnavailable):
        return f"{type(error).__name__}: {error}"
    status = getattr(error, "status_code", None)
    return type(error).__name__ + (f" status={status}" if status else "")


class HybridRetriever:
    def __init__(
        self,
        bm25: BM25Index,
        dense: DenseIndex | Callable[[], Any] | None,
        load_embedder: Callable[[], Any],
        *,
        fuse: bool = True,
        candidates: int = 20,
        rrf_k: int = 60,
        min_dense_score: float = MIN_DENSE_SCORE,
        require_confidence: bool = False,
    ) -> None:
        self._bm25 = bm25
        opener = dense if dense is not None and not hasattr(dense, "search") else None
        self._open_dense = opener
        self._dense = None if opener is not None else dense
        self._fuse = fuse
        self._load_embedder = load_embedder
        self._candidates = candidates
        self._rrf_k = rrf_k
        self._min_dense_score = min_dense_score
        # For a side collection: say nothing unless the match is close, rather than any shared word.
        self._require_confidence = require_confidence
        self._embedder: Any = None
        self._state = "loading" if dense is not None else "off"
        self._reason = "embedding model loading" if dense is not None else "dense vectors unavailable"
        self._mode = "hybrid" if fuse else "dense"
        self._query_failures = 0

    def start(self) -> None:
        if self._dense is None and self._open_dense is None:
            return
        threading.Thread(target=self.load, name="embedder-load", daemon=True).start()

    def load(self) -> None:
        """Load the embedder now, in this thread (offline evaluation); `start` runs it in the background."""
        assert self._dense is not None or self._open_dense is not None
        try:
            if self._dense is None:
                self._dense = self._open_dense()
            embedder = self._load_embedder()
            probe = np.asarray(embedder.embed_documents([index_text(self._dense.chunk(0))]))[0]
            cosine = float(np.dot(probe, self._dense.vector(0)))
            if cosine < PARITY_MIN:
                raise DenseUnavailable(f"model output differs from committed vectors (cosine {cosine:.3f})")
        except Exception as e:  # any failure leaves BM25 serving
            self._reason = _describe(e)
            self._state = "off"
            log.warning("dense retrieval off: %s", self._reason)
            return
        self._embedder = embedder
        self._state = "ready"
        log.info("dense retrieval ready")

    def __len__(self) -> int:
        return len(self._bm25)

    def status(self) -> dict[str, str]:
        if self._state == "ready":
            if self._query_failures:
                return {"retrieval": self._mode, "query_embed_failures": str(self._query_failures)}
            return {"retrieval": self._mode}
        return {"retrieval": "bm25", "dense": self._state, "reason": self._reason}

    def search(self, query: str, k: int, project: str | None = None) -> list[Hit]:
        return self.search_scored(query, k, project)[0]

    def search_scored(self, query: str, k: int, project: str | None = None) -> tuple[list[Hit], bool]:
        """The hits, and whether their scores are cosines (not BM25 or fused ranks)."""
        began = time.perf_counter()
        hits, cosine = self._search(query, k, project)
        # Server-side latency without the question text (Render logs; no demo quota spent).
        log.info("retrieval %s %.1f ms, %d hits", self.status()["retrieval"], (time.perf_counter() - began) * 1000, len(hits))
        return hits, cosine

    def _search(self, query: str, k: int, project: str | None = None) -> tuple[list[Hit], bool]:
        lexical = self._bm25.search(query, max(k, self._candidates), project)
        if not lexical and not tokenize_query(query):
            return [], False  # nothing searchable ("how?", "q"): dense alone would match noise
        embedder = self._embedder
        if embedder is None or self._dense is None:
            return lexical[:k], False
        try:
            vector = embedder.embed_query(query)
            # A remote vector store (Qdrant Cloud) can fail per query too.
            semantic = self._dense.search(vector, max(k, self._candidates), project)
        except Exception as e:
            self._query_failures += 1
            log.warning("dense retrieval failed (%d so far), answering with BM25: %s", self._query_failures, _describe(e))
            return lexical[:k], False
        confident = bool(semantic) and semantic[0].score >= self._min_dense_score
        if self._require_confidence and not confident:
            return [], True
        if not lexical and not confident:
            return [], False  # nothing matches: let the pipeline abstain without an LLM call
        if not self._fuse:
            return (semantic[:k], True) if confident else (lexical[:k], False)
        return rrf([lexical, semantic], k, self._rrf_k), False
