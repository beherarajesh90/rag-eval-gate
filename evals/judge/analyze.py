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
from evals.judge.schema import METRICS, Example, Labels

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


def paired_rate_difference(flags_a: Sequence[bool], flags_b: Sequence[bool], seed: int = 0, level: float = 0.95) -> dict[str, Any]:
    """Share of True in `flags_a` minus `flags_b` (one flag per answer, same answers), with a bootstrap interval at `level`.

    Used to read a flip rate against another: a bias probe against plain reruns, or one route against another."""
    n = len(flags_a)
    pairs = [int(a) - int(b) for a, b in zip(flags_a, flags_b, strict=True)]
    rng = random.Random(seed)
    resamples = RESAMPLES if level <= 0.95 else RESAMPLES * 10  # the far tails need more draws
    samples = sorted(sum(pairs[rng.randrange(n)] for _ in range(n)) / n for _ in range(resamples))
    tail = (1 - level) / 2
    ci = [round(samples[int(tail * len(samples))], 4), round(samples[int((1 - tail) * len(samples)) - 1], 4)]
    return {"difference": round(sum(pairs) / n, 4), "ci": ci}


def read_bias(
    base: Mapping[str, Mapping[str, bool]], noise: Mapping[str, Mapping[str, bool]],
    probes: Mapping[str, Mapping[str, Mapping[str, bool]]], level: float = 0.95,
) -> dict[str, dict[str, dict[str, Any]]]:
    """The pre-written rule: per probe and metric, is the flip rate against `base` higher or lower than a plain rerun's?

    All three arguments hold verdicts per answer id (noise and probes as saved by their runners). Only answers
    present in the base, the rerun and the probe are compared. `separated` means the interval excludes zero."""
    out: dict[str, dict[str, dict[str, Any]]] = {}
    for name, verdicts in probes.items():
        ids = sorted(set(base) & set(noise) & set(verdicts))
        out[name] = {}
        for m in METRICS:
            probe_flips = [verdicts[i][m] != base[i][m] for i in ids]
            noise_flips = [noise[i][m] != base[i][m] for i in ids]
            r = paired_rate_difference(probe_flips, noise_flips, level=level)
            out[name][m] = r | {"n": len(ids), "flips": sum(probe_flips), "noise_flips": sum(noise_flips),
                                "separated": r["ci"][0] > 0 or r["ci"][1] < 0}
    return out
