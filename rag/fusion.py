"""Reciprocal rank fusion (Cormack et al., 2009): score = sum of 1 / (rrf_k + rank)."""

from __future__ import annotations

from rag.types import Chunk, Hit


def rrf(rankings: list[list[Hit]], k: int, rrf_k: int = 60) -> list[Hit]:
    """Fuse rankings by chunk id. Ties keep first appearance (the first list's order
    first). Returns at most k hits, ranked from 1, scored by fused score."""
    scores: dict[str, float] = {}
    first: dict[str, int] = {}
    chunks: dict[str, Chunk] = {}
    for ranking in rankings:
        for hit in ranking:
            cid = hit.chunk.id
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (rrf_k + hit.rank)
            if cid not in first:
                first[cid] = len(first)
                chunks[cid] = hit.chunk
    ordered = sorted(scores, key=lambda cid: (-scores[cid], first[cid]))[: max(k, 0)]
    return [Hit(chunk=chunks[cid], score=scores[cid], rank=n) for n, cid in enumerate(ordered, start=1)]
