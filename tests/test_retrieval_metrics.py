"""Per-question retrieval metrics on hand-computed examples."""

import math

from evals.metrics.retrieval import GoldTarget, all_gold_at_k, matches, mrr_at_k, ndcg_at_k, recall_at_k
from rag.types import Chunk


def chunk(source="a.md", anchor="x", start=-1, end=-1, id=None):
    return Chunk(id or f"{source}#{anchor}:{start}", "p", source, ("H",), anchor, "u", "t", start, end)


A, B, C = GoldTarget("a.md", "x"), GoldTarget("b.md", "y"), GoldTarget("c.md", "z")
MISS = chunk("m.md", "miss")


def test_same_section_counts_once_in_both_modes():
    hits = [chunk("a.md", "x", id="1"), chunk("a.md", "x", id="2")]
    assert matches(hits, [A], mode="all") == [0, None]
    assert matches(hits, [A], mode="any") == [0, None]
    assert ndcg_at_k(matches(hits, [A], mode="all"), 1, 10) == 1.0


def test_any_mode_credits_only_first_alternative():
    hits = [chunk("a.md", "x"), MISS, chunk("b.md", "y")]
    m = matches(hits, [A, B], mode="any")
    assert m == [0, None, None]
    assert ndcg_at_k(m, 1, 10) == 1.0


def test_multi_hop_metrics():
    hits = [MISS, chunk("a.md", "x"), MISS, MISS, chunk("b.md", "y")]
    m = matches(hits, [A, B], mode="all")
    assert m == [None, 0, None, None, 1]
    assert recall_at_k(m, 4) == 1.0
    assert all_gold_at_k(m, 2, 4) == 0.0
    assert all_gold_at_k(m, 2, 10) == 1.0
    assert mrr_at_k(m, 10) == 0.5
    expected = (1 / math.log2(3) + 1 / math.log2(6)) / (1 + 1 / math.log2(3))
    assert abs(ndcg_at_k(m, 2, 10) - expected) < 1e-9


def test_no_match_is_zero():
    m = matches([MISS, MISS], [A], mode="any")
    assert (recall_at_k(m, 4), mrr_at_k(m, 10), ndcg_at_k(m, 1, 10)) == (0.0, 0.0, 0.0)


def test_span_rule():
    section = GoldTarget("a.md", "x", 0, 1000)
    assert matches([chunk("a.md", "other", 940, 1040)], [section], mode="any") == [0]  # 60 of 100 chars
    assert matches([chunk("a.md", "other", 960, 1060)], [section], mode="any") == [None]  # 40 of 100
    assert matches([chunk("a.md", "other", 400, 1300)], [section], mode="any") == [0]  # 600 of the section
    assert matches([chunk("b.md", "x", 0, 1000)], [section], mode="any") == [None]  # other page


def test_anchor_fallback_when_a_span_is_missing():
    assert matches([chunk("a.md", "x", -1, -1)], [GoldTarget("a.md", "x", 0, 10)], mode="any") == [0]
    assert matches([chunk("a.md", "x", 0, 10)], [A], mode="any") == [0]
    assert matches([chunk("a.md", "y")], [A], mode="any") == [None]
