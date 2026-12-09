"""Judge analysis that needs no human labels (P2b).

`negative_recall` uses the rule-built negatives, whose correct answer is known by construction:
citations moved to another passage (citations_ok should be false) and an answer paired with another
question (correct should be false). `paired_kappa_difference` compares two judges on the same items
by resampling the same example indexes for both, which is the paired test the project's decision rule
(D17) asks for. A moved citation can occasionally land on a passage that still supports the sentence,
so recall below 100% is not always a judge error.
"""

from __future__ import annotations

import random
from collections.abc import Mapping, Sequence
from typing import Any

from evals.judge.calibrate import RESAMPLES, cohen_kappa
from evals.judge.schema import Example, Labels

NEGATIVES = {"miscited": "citations_ok", "off_question": "correct"}


def negative_recall(examples: Sequence[Example], verdicts: Mapping[str, Labels]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for kind, metric in NEGATIVES.items():
        judged = [verdicts[e.id] for e in examples if e.perturbation == kind and e.id in verdicts]
        out[kind] = {"caught": sum(not getattr(v, metric) for v in judged), "total": len(judged), "metric": metric}
    return out


def paired_kappa_difference(ref: Sequence[bool], judge_a: Sequence[bool], judge_b: Sequence[bool], seed: int = 0) -> dict[str, Any]:
    """kappa(ref, a) minus kappa(ref, b), with a 95% bootstrap interval over shared example indexes."""
    n = len(ref)

    def diff(idx: Sequence[int]) -> float | None:
        ka = cohen_kappa([ref[i] for i in idx], [judge_a[i] for i in idx])
        kb = cohen_kappa([ref[i] for i in idx], [judge_b[i] for i in idx])
        return None if ka is None or kb is None else ka - kb

    point = diff(range(n))
    rng = random.Random(seed)
    samples = sorted(d for _ in range(RESAMPLES) if (d := diff([rng.randrange(n) for _ in range(n)])) is not None)
    ci = [round(samples[int(0.025 * len(samples))], 4), round(samples[int(0.975 * len(samples)) - 1], 4)] if samples else None
    return {"difference": None if point is None else round(point, 4), "ci": ci}
