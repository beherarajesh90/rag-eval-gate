"""Bootstrap confidence intervals (percentile method, fixed seed: reruns match)."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

RESAMPLES = 2000
ALPHA = 0.05


def _interval(values: np.ndarray, resamples: int, alpha: float, seed: int) -> tuple[float, float, float]:
    if values.size == 0:
        raise ValueError("no values")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, values.size, size=(resamples, values.size))
    means = values[idx].mean(axis=1)
    low, high = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return float(values.mean()), float(low), float(high)


def bootstrap_ci(values: Sequence[float], *, resamples: int = RESAMPLES, alpha: float = ALPHA, seed: int = 0) -> tuple[float, float, float]:
    """Mean and its (1 - alpha) interval."""
    return _interval(np.asarray(values, dtype=float), resamples, alpha, seed)


def paired_delta(
    a: Sequence[float], b: Sequence[float], *, resamples: int = RESAMPLES, alpha: float = ALPHA, seed: int = 0
) -> tuple[float, float, float]:
    """Mean of b - a and its interval, resampling the same questions for both."""
    if len(a) != len(b):
        raise ValueError(f"paired values differ in length: {len(a)} and {len(b)}")
    return _interval(np.asarray(b, dtype=float) - np.asarray(a, dtype=float), resamples, alpha, seed)
