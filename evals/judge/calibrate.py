"""Agreement between the judge and the owner's labels (P2b).

Kappa is reported with raw agreement, the confusion counts and a seeded bootstrap interval,
because with one label nearly constant, raw agreement alone flatters a judge that always says yes.
Only human labels count; drafts are never the reference.
"""

from __future__ import annotations

import random
from collections.abc import Mapping, Sequence

from evals.judge.judge import Verdict
from evals.judge.rubric import RUBRIC_VERSION
from evals.judge.schema import METRICS, Example, Labels

RESAMPLES = 2000


def cohen_kappa(human: Sequence[bool], judge: Sequence[bool]) -> float | None:
    n = len(human)
    agree = sum(h == j for h, j in zip(human, judge, strict=True)) / n
    p_h, p_j = sum(human) / n, sum(judge) / n
    expected = p_h * p_j + (1 - p_h) * (1 - p_j)
    if expected == 1:
        return None
    return (agree - expected) / (1 - expected)


def _confusion(human: Sequence[bool], judge: Sequence[bool]) -> dict[str, int]:
    pairs = list(zip(human, judge, strict=True))
    return {"tp": sum(h and j for h, j in pairs), "fp": sum((not h) and j for h, j in pairs),
            "fn": sum(h and (not j) for h, j in pairs), "tn": sum((not h) and (not j) for h, j in pairs)}


def agreement(human: Sequence[bool], judge: Sequence[bool], seed: int = 0) -> dict:
    n = len(human)
    kappa = cohen_kappa(human, judge)
    rng = random.Random(seed)
    samples = []
    for _ in range(RESAMPLES):
        idx = [rng.randrange(n) for _ in range(n)]
        k = cohen_kappa([human[i] for i in idx], [judge[i] for i in idx])
        if k is not None:
            samples.append(k)
    samples.sort()
    ci = [round(samples[int(0.025 * len(samples))], 4), round(samples[int(0.975 * len(samples)) - 1], 4)] if samples and kappa is not None else None
    return {
        "n": n,
        "agreement": sum(h == j for h, j in zip(human, judge, strict=True)) / n,
        "kappa": None if kappa is None else round(kappa, 4),
        "kappa_ci": ci,
        "human_true_rate": sum(human) / n,
        "judge_true_rate": sum(judge) / n,
        "confusion": _confusion(human, judge),
    }


def report(examples: Sequence[Example], verdicts: Sequence[Verdict], reference: Mapping[str, Labels] | None = None) -> dict:
    """Agreement with the owner's labels, or with an explicit `reference` (for example Gemma's LLM labels).

    A reference is never written into an example's `human` field, so an LLM label cannot be mistaken for a human one."""
    by_id = {e.id: e for e in examples}
    pairs = []
    skipped = 0  # owner labels made under another rubric version are not comparable (D22)
    for v in verdicts:
        if reference is not None:
            ref = reference.get(v.id)
        else:
            e = by_id[v.id]
            ref = e.human
            if ref is not None and e.rubric_version != RUBRIC_VERSION:
                skipped += 1
                continue
        if ref is not None and v.labels is not None:
            pairs.append((ref, v.labels))
    out: dict = {"n": len(pairs)}
    if skipped:
        out["skipped_other_rubric"] = skipped
    if not pairs:
        return out
    for m in METRICS:
        out[m] = agreement([getattr(h, m) for h, _ in pairs], [getattr(j, m) for _, j in pairs])
    return out
