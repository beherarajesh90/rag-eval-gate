"""Compare Gemma's labels with Claude's drafts and list where they differ (P2b, D21).

Both are LLM labels, so this measures how much two models agree, not how well either matches a
person. The disagreement list leaves out the blind examples on purpose: the owner labels those
unprompted in the labelling tool, and showing them two model opinions first would anchor that
sample, which is the only unbiased human sample the project has.

Usage: python -m evals.judge.compare_labels
"""

from __future__ import annotations

import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from evals.judge.calibrate import agreement
from evals.judge.judge import PROMPT_DIGEST
from evals.judge.rubric import RUBRIC_VERSION
from evals.judge.schema import METRICS, Example, read_examples

ROOT = Path(__file__).resolve().parents[2]
V0 = ROOT / "evals" / "judge" / "v0"


def compare(
    examples: Sequence[Example], drafts: Mapping[str, Mapping[str, Any]], gemma: Mapping[str, Mapping[str, Any]]
) -> dict[str, Any]:
    by_id = {e.id: e for e in examples}
    ids = sorted(i for i in gemma if i in drafts and i in by_id)
    out: dict[str, Any] = {"n": len(ids), "per_metric": {}, "disagreements": [], "blind_dropped": 0}
    for m in METRICS:
        out["per_metric"][m] = agreement([bool(drafts[i][m]) for i in ids], [bool(gemma[i][m]) for i in ids])
    for i in ids:
        diff = [m for m in METRICS if bool(drafts[i][m]) != bool(gemma[i][m])]
        if not diff:
            continue
        if by_id[i].blind:
            out["blind_dropped"] += 1
            continue
        out["disagreements"].append({"id": i, "differs_on": diff, "claude_draft": {m: bool(drafts[i][m]) for m in METRICS},
                                     "gemma": {m: bool(gemma[i][m]) for m in METRICS}})
    return out


# The LLM labelers: their file name stem (without the split) per name.
REFERENCES = {"gemma": f"gemma-labels-{RUBRIC_VERSION}", "deepseek": f"labels-{RUBRIC_VERSION}-deepseek-v4.1-flash"}


def llm_labels(name: str) -> tuple[dict[str, dict[str, bool]], dict[str, dict[str, Any]], str]:
    """One labeler's frozen labels for the current rubric version, its reasons, and the digest of its prompt.

    Labels made with a different prompt are refused: comparing them would measure the rule change, not the judge."""
    labels: dict[str, dict[str, bool]] = {}
    reasons: dict[str, dict[str, Any]] = {}
    digest = ""
    for split in ("dev", "test"):
        file = f"{REFERENCES[name]}-{split}.json"
        data = json.loads((V0 / file).read_text(encoding="utf-8"))
        digest = data["meta"]["prompt_digest"]
        if digest != PROMPT_DIGEST:
            raise ValueError(f"{file} was labelled with a different prompt ({digest[:7]}, not {PROMPT_DIGEST[:7]})")
        for v in data["verdicts"]:
            if v["labels"]:
                labels[v["id"]] = v["labels"]
                reasons[v["id"]] = {k: v["raw"][k] for k in ("unsupported_claims", "correctness_problems", "citation_problems")}
    return labels, reasons, digest


def gemma_labels() -> tuple[dict[str, dict[str, bool]], dict[str, dict[str, Any]], str]:
    return llm_labels("gemma")


def main() -> int:
    examples = read_examples(V0 / "examples.jsonl")
    drafts = json.loads((V0 / "drafts.json").read_text(encoding="utf-8"))
    gemma, reasons, _ = gemma_labels()
    result = compare(examples, drafts, gemma)
    for row in result["disagreements"]:
        row["gemma_reasons"] = reasons[row["id"]]
    (V0 / "disagreements.json").write_text(json.dumps(result["disagreements"], indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(f"{result['n']} labelled; {len(result['disagreements'])} listed, {result['blind_dropped']} blind left out")
    for m, a in result["per_metric"].items():
        print(f"{m}: agreement {a['agreement']:.3f}, kappa {a['kappa']} {a['kappa_ci']}, "
              f"claude yes {a['human_true_rate']:.2f}, gemma yes {a['judge_true_rate']:.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
