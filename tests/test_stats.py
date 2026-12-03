"""Bootstrap intervals: deterministic, paired, and exact on constant data."""

import pytest

from evals.metrics.stats import bootstrap_ci, paired_delta


def test_constant_values():
    assert bootstrap_ci([1.0] * 10) == (1.0, 1.0, 1.0)


def test_deterministic_with_seed():
    values = [0, 1, 1, 0, 1, 0, 0, 1, 1, 1]
    assert bootstrap_ci(values) == bootstrap_ci(values)
    mean, low, high = bootstrap_ci(values)
    assert mean == 0.6 and low < mean < high


def test_paired_delta():
    assert paired_delta([0.5, 1.0], [0.5, 1.0]) == (0.0, 0.0, 0.0)
    mean, low, high = paired_delta([1.0] * 40, [0.0] * 40)
    assert (mean, low, high) == (-1.0, -1.0, -1.0)
    with pytest.raises(ValueError):
        paired_delta([1.0], [1.0, 0.0])


def test_empty_values():
    with pytest.raises(ValueError):
        bootstrap_ci([])
