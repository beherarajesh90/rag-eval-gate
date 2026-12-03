"""D17 selection rule: paired bootstrap decides 'better'; the cheapest survivor wins."""

import pytest

from evals.select import select

STRONG = [1.0] * 30 + [0.0] * 10
WEAK = [1.0] * 5 + [0.0] * 35
MID = [1.0] * 20 + [0.0] * 20


def test_cheapest_wins_a_tie():
    out = select({"a": MID, "b": list(MID)}, {"a": (0,), "b": (1,)})
    assert out["winner"] == "a" and out["survivors"] == ["a", "b"]


def test_significantly_better_expensive_model_wins():
    out = select({"cheap": WEAK, "pricey": STRONG}, {"cheap": (0,), "pricey": (3,)})
    assert out["winner"] == "pricey"
    assert out["beaten_by"]["cheap"] == ["pricey"] and out["beaten_by"]["pricey"] == []
    mean, low, high = out["vs_winner"]["cheap"]
    assert mean == pytest.approx(-0.625) and high < 0
    assert out["vs_winner"]["pricey"] == [0.0, 0.0, 0.0]


def test_equal_cost_tie_goes_to_higher_mean():
    nearly = [1.0] * 21 + [0.0] * 19  # one question more, not separable
    out = select({"a": MID, "b": nearly}, {"a": (0,), "b": (0,)})
    assert out["winner"] == "b" and out["survivors"] == ["a", "b"]


def test_beaten_candidate_is_excluded_even_if_cheapest():
    out = select({"cheap": WEAK, "mid": MID, "strong": STRONG}, {"cheap": (0,), "mid": (1,), "strong": (2,)})
    assert "cheap" not in out["survivors"]


def test_single_candidate_wins():
    assert select({"only": MID}, {"only": (0,)})["winner"] == "only"


def test_lengths_must_match():
    with pytest.raises(ValueError):
        select({"a": MID, "b": MID[:-1]}, {"a": (0,), "b": (0,)})
