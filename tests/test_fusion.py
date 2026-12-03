"""Reciprocal rank fusion."""

from rag.fusion import rrf
from rag.types import Chunk, Hit


def _hits(*ids):
    return [Hit(Chunk(i, "p", "s", (), "", "u", i), 1.0, n) for n, i in enumerate(ids, start=1)]


def test_rrf_rewards_agreement():
    fused = rrf([_hits("a", "b", "c"), _hits("x", "b", "y")], k=3)
    assert fused[0].chunk.id == "b"


def test_rrf_ties_keep_first_list_order():
    fused = rrf([_hits("a"), _hits("x")], k=2)
    assert [h.chunk.id for h in fused] == ["a", "x"]


def test_rrf_truncates_and_renumbers():
    fused = rrf([_hits("a", "b", "c", "d"), _hits("d", "c")], k=2)
    assert [h.rank for h in fused] == [1, 2]
    assert len(fused) == 2
    assert fused[0].score >= fused[1].score


def test_rrf_with_one_empty_list_is_that_list():
    fused = rrf([[], _hits("a", "b")], k=5)
    assert [h.chunk.id for h in fused] == ["a", "b"]
    assert fused[0].score == 1 / 61
