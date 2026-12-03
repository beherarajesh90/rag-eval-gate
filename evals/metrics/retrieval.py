"""Per-question retrieval metrics against section-level gold (D5).

A chunk hits a gold section by span overlap when both spans are known: the overlap is
at least half the chunk or at least half the section. Otherwise it hits when source and
anchor are equal, which is exact for heading chunks (they never cross sections).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from rag.types import Chunk


@dataclass(frozen=True)
class GoldTarget:
    source: str
    anchor: str
    start: int = -1
    end: int = -1


def _hits(chunk: Chunk, target: GoldTarget) -> bool:
    if chunk.source != target.source:
        return False
    if min(chunk.start, chunk.end, target.start, target.end) < 0:
        return chunk.anchor == target.anchor
    overlap = min(chunk.end, target.end) - max(chunk.start, target.start)
    if overlap <= 0:
        return False
    return 2 * overlap >= chunk.end - chunk.start or 2 * overlap >= target.end - target.start


def matches(hits: list[Chunk], gold: list[GoldTarget], *, mode: str) -> list[int | None]:
    """For each rank, the index of the gold target credited there, or None.

    mode "all" (multi-hop): each gold is credited once, at its first hit.
    mode "any" (single-hop with alternatives): only the first hit of any gold counts.
    """
    if mode not in ("all", "any"):
        raise ValueError(f"unknown mode {mode!r}")
    credited: set[int] = set()
    out: list[int | None] = []
    for chunk in hits:
        found = None
        if not (mode == "any" and credited):
            for i, target in enumerate(gold):
                if i not in credited and _hits(chunk, target):
                    found = i
                    credited.add(i)
                    break
        out.append(found)
    return out


def recall_at_k(m: list[int | None], k: int) -> float:
    return float(any(x is not None for x in m[:k]))


def all_gold_at_k(m: list[int | None], n_needed: int, k: int) -> float:
    return float(sum(x is not None for x in m[:k]) >= n_needed)


def mrr_at_k(m: list[int | None], k: int) -> float:
    for rank, x in enumerate(m[:k], start=1):
        if x is not None:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(m: list[int | None], n_needed: int, k: int) -> float:
    dcg = sum(1.0 / math.log2(rank + 1) for rank, x in enumerate(m[:k], start=1) if x is not None)
    ideal = sum(1.0 / math.log2(rank + 1) for rank in range(1, min(n_needed, k) + 1))
    return dcg / ideal if ideal else 0.0
