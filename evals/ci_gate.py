"""Retrieval gate (D7): a metric fails only when it drops by more than its threshold AND
the paired-bootstrap 95% interval of the drop excludes 0, against the committed baseline.

Usage: python -m evals.ci_gate evals/results/baseline.json evals/results/latest.json [--system hybrid]
Exit 1 when the gate fails. Prints a markdown table.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from evals.metrics.stats import paired_delta

THRESHOLDS = {"recall@4": 0.05, "mrr@10": 0.05, "ndcg@10": 0.05}


def _rows(results: dict, system: str) -> dict[str, dict]:
    if system not in results["systems"]:
        raise KeyError(f"system {system!r} not in results (have {sorted(results['systems'])})")
    return {r["id"]: r for r in results["systems"][system]["per_question"] if r.get("category") != "unanswerable"}


def gate(baseline: dict, latest: dict, system: str = "hybrid") -> tuple[bool, str]:
    base, new = _rows(baseline, system), _rows(latest, system)
    ids = sorted(set(base) & set(new))
    notes = []
    if baseline.get("golden_digest") != latest.get("golden_digest"):
        notes.append("Note: the golden set changed since the baseline; comparing the questions in both.")
    if baseline.get("chunks_digest") != latest.get("chunks_digest"):
        notes.append("Note: the chunks changed since the baseline.")
    missing = sorted(set(base) - set(new))
    if not ids:
        return False, f"Retrieval gate, system `{system}`: FAIL, no questions in common with the baseline (wrong split or renamed ids?)."
    lines = [f"Retrieval gate, system `{system}`, {len(ids)} paired questions", "", "| metric | baseline | latest | delta | 95% interval | verdict |", "|---|---|---|---|---|---|"]
    ok = not missing
    for metric, threshold in THRESHOLDS.items():
        a = [base[i][metric] for i in ids]
        b = [new[i][metric] for i in ids]
        delta, low, high = paired_delta(a, b)
        failed = -delta > threshold and high < 0
        ok &= not failed
        lines.append(
            f"| {metric} | {sum(a) / len(a):.3f} | {sum(b) / len(b):.3f} | {delta:+.3f} | [{low:+.3f}, {high:+.3f}] | {'FAIL' if failed else 'pass'} |"
        )
    if missing:
        notes.append(
            f"FAIL: {len(missing)} baseline questions are missing from the latest run ({', '.join(missing)}). "
            "Dropping questions can hide a regression; if it is intended, refresh evals/results/baseline.json in the same change."
        )
    return ok, "\n".join(lines + ([""] + notes if notes else []))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m evals.ci_gate", description="Compare retrieval results with the baseline.")
    parser.add_argument("baseline", type=Path)
    parser.add_argument("latest", type=Path)
    parser.add_argument("--system", default="hybrid")
    args = parser.parse_args(argv)
    ok, table = gate(json.loads(args.baseline.read_text(encoding="utf-8")), json.loads(args.latest.read_text(encoding="utf-8")), args.system)
    print(table)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
