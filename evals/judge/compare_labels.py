"""Compare two LLM labelers (Gemma and DeepSeek) and list where they differ (P2b, D21, D23).

Both are LLM labels, so this measures how much two models agree, not how well either matches a
person. Claude's drafts are not used: they were written under the older rubric. The disagreement
list leaves out the blind examples on purpose: the owner labels those unprompted in the labelling
tool, and showing them two model opinions first would anchor that sample, which is the only
unbiased human sample the project has.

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
    examples: Sequence[Example], first: Mapping[str, Mapping[str, Any]], second: Mapping[str, Mapping[str, Any]],
    names: tuple[str, str] = ("first", "second"),
) -> dict[str, Any]:
    by_id = {e.id: e for e in examples}
    ids = sorted(i for i in second if i in first and i in by_id)
    out: dict[str, Any] = {"n": len(ids), "per_metric": {}, "disagreements": [], "blind_dropped": 0}
    for m in METRICS:
        out["per_metric"][m] = agreement([bool(first[i][m]) for i in ids], [bool(second[i][m]) for i in ids])
    for i in ids:
        diff = [m for m in METRICS if bool(first[i][m]) != bool(second[i][m])]
        if not diff:
            continue
        if by_id[i].blind:
            out["blind_dropped"] += 1
            continue
        out["disagreements"].append({"id": i, "differs_on": diff} | {n: {m: bool(src[i][m]) for m in METRICS} for n, src in zip(names, (first, second), strict=True)})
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
    deepseek, deepseek_reasons, _ = llm_labels("deepseek")
    gemma, gemma_reasons, _ = llm_labels("gemma")
    result = compare(examples, deepseek, gemma, names=("deepseek", "gemma"))
    for row in result["disagreements"]:
        row["deepseek_reasons"] = deepseek_reasons[row["id"]]
        row["gemma_reasons"] = gemma_reasons[row["id"]]
    (V0 / "disagreements.json").write_text(json.dumps(result["disagreements"], indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(f"rubric {RUBRIC_VERSION}: {result['n']} labelled by both; {len(result['disagreements'])} listed, {result['blind_dropped']} blind left out")
    for m, a in result["per_metric"].items():
        print(f"{m}: agreement {a['agreement']:.3f}, kappa {a['kappa']} {a['kappa_ci']}, "
              f"deepseek yes {a['human_true_rate']:.2f}, gemma yes {a['judge_true_rate']:.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
