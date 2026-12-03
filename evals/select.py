"""The D17 selection rule.

A candidate is beaten when another candidate is better on the same questions by a paired
bootstrap whose 95% interval excludes 0. Among the candidates nobody beats, the cheapest to
serve wins; equal cost goes to the higher mean. No multiple-comparison correction is applied.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from evals.metrics.stats import paired_delta


def select(scores: dict[str, Sequence[float]], cost: dict[str, tuple]) -> dict[str, Any]:
    names = list(scores)
    lengths = {len(v) for v in scores.values()}
    if len(lengths) != 1:
        raise ValueError(f"every candidate must be scored on the same questions; lengths {sorted(lengths)}")
    beaten_by = {n: sorted(o for o in names if o != n and paired_delta(scores[n], scores[o])[1] > 0) for n in names}
    survivors = sorted(n for n in names if not beaten_by[n])
    winner = min(survivors, key=lambda n: (cost[n], -float(np.mean(scores[n]))))
    return {
        "winner": winner,
        "survivors": survivors,
        "beaten_by": beaten_by,
        "vs_winner": {n: [float(x) for x in paired_delta(scores[winner], scores[n])] for n in names},
    }
