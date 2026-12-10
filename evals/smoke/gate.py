"""The generation gate: same rule as retrieval (D7), on the dev questions.

A gated metric fails only when it drops by more than its threshold AND the paired-bootstrap
95% interval of the drop excludes 0. `faithful` and `citations_ok` are shown but never fail:
the judge sees only about half of what the labelers mark wrong there, and passage order or
filler can move them (docs/judge-calibration.md). An item that did not run, or is missing,
fails the gate. A different judge model, route or prompt is not compared at all.

Usage: python -m evals.smoke.gate evals/smoke/baseline.json evals/smoke/latest.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from evals.metrics.stats import paired_delta

GATED = {"answered": 0.05, "gold_in_context": 0.05, "cites_gold": 0.05, "valid_citations": 0.05,
         "abstained": 0.05, "correct": 0.05}
REPORTED = ("faithful", "citations_ok")
SAME_JUDGE = ("judge_model", "judge_route", "judge_prompt_digest")
TITLE = "Generation gate (dev questions)"


def gate(baseline: dict, latest: dict) -> tuple[bool, str]:
    changed = [k for k in SAME_JUDGE if baseline["meta"].get(k) != latest["meta"].get(k)]
    if changed:
        return False, (f"{TITLE}: FAIL, not compared: {', '.join(changed)} differs from the baseline. "
                       "If the change is intended, refresh evals/smoke/baseline.json in the same change.")
    base = {r["id"]: r["metrics"] for r in baseline["per_question"] if r["status"] == "ok"}
    rows = {r["id"]: r for r in latest["per_question"]}
    new = {i: r["metrics"] for i, r in rows.items() if r["status"] == "ok"}
    lost = sorted(set(base) - set(new))
    lines = [f"{TITLE}, {len(set(base) & set(new))} paired questions", "",
             "| metric | n | baseline | latest | delta | 95% interval | verdict |", "|---|---|---|---|---|---|---|"]
    ok = not lost
    for metric in (*GATED, *REPORTED):
        ids = sorted(i for i in set(base) & set(new) if base[i][metric] is not None and new[i][metric] is not None)
        if not ids:
            continue
        a, b = [float(base[i][metric]) for i in ids], [float(new[i][metric]) for i in ids]
        delta, low, high = paired_delta(a, b)
        failed = metric in GATED and -delta > GATED[metric] and high < 0
        ok &= not failed
        verdict = "report only" if metric in REPORTED else "FAIL" if failed else "pass"
        lines.append(f"| {metric} | {len(ids)} | {sum(a) / len(a):.3f} | {sum(b) / len(b):.3f} | {delta:+.3f} "
                     f"| [{low:+.3f}, {high:+.3f}] | {verdict} |")
    if lost:
        why = "; ".join(f"{i}: {rows[i].get('reason', '?') if i in rows else 'missing'}" for i in lost[:5])
        lines += ["", f"FAIL: {len(lost)} baseline questions did not run ({why}{'; ...' if len(lost) > 5 else ''}).",
                  "If retrieval, a prompt or a model changed, refresh locally with "
                  "`python -m evals.smoke.run --env-file .env --out evals/smoke/latest.json` and commit `evals/smoke/cache/`."]
    return ok, "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m evals.smoke.gate", description="Compare a smoke run with its baseline.")
    parser.add_argument("baseline", type=Path)
    parser.add_argument("latest", type=Path)
    args = parser.parse_args(argv)
    ok, table = gate(*(json.loads(p.read_text(encoding="utf-8")) for p in (args.baseline, args.latest)))
    print(table)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
