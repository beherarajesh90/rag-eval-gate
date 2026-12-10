"""How far the judge and the LLM labelers agree with the owner's labels (P2b).

It reads the committed result files and the labelled examples, calls no model, needs no key, and
never writes to the examples. Each split is reported apart: test is the figure to quote, because
dev is where a judge prompt may be chosen. Only owner labels made under the current rubric count.

Usage: python -m evals.judge.owner_report [--out FILE]
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from evals.judge.calibrate import report
from evals.judge.compare_labels import REFERENCES
from evals.judge.judge import PROMPT_DIGEST, Verdict
from evals.judge.rubric import RUBRIC_VERSION
from evals.judge.schema import METRICS, SPLITS, Example, Labels, read_examples

V0 = Path(__file__).resolve().parent / "v0"
# The judge of record: the free Gemini route, whose files are named by split before the model.
JUDGE_FILE = "judge-" + RUBRIC_VERSION + "-{split}-gemini-3.1-flash-lite.json"


def stored_labels(folder: Path, stem: str, pattern: str = "{stem}-{split}.json") -> dict[str, Labels]:
    """The labels one model gave, from its committed result files. A failed verdict has none."""
    out: dict[str, Labels] = {}
    for split in SPLITS:
        file = folder / pattern.format(stem=stem, split=split)
        data = json.loads(file.read_text(encoding="utf-8"))
        digest = data["meta"]["prompt_digest"]
        if digest != PROMPT_DIGEST:
            raise ValueError(f"{file.name} was made with a different prompt ({digest[:7]}, not {PROMPT_DIGEST[:7]})")
        out.update({v["id"]: Labels(**v["labels"]) for v in data["verdicts"] if v["labels"]})
    return out


# Travels with the figures: reading test errors led to the rule that counts the bracket markers.
CAVEAT = ("v2 test figures are not a clean held-out result: reading test-split errors led to a rule change "
          "(see docs/judge-calibration.md).")


def _against(owned: Sequence[Example], models: Mapping[str, Mapping[str, Labels]]) -> dict[str, Any]:
    """Each model's agreement with the owner on these examples."""
    out = {}
    for name, labels in models.items():
        figures = report(owned, [Verdict(e.id, labels[e.id], {}, False, "") for e in owned if e.id in labels])
        for m in METRICS:
            if m in figures and figures[m]["human_true_rate"] in (0.0, 1.0):
                answer = "yes" if figures[m]["human_true_rate"] else "no"
                figures[m] |= {"kappa": None, "kappa_ci": None, "kappa_note": f"your labels are all {answer}"}
        out[name] = figures
    return out


def owner_report(
    examples: Sequence[Example], models: Mapping[str, Mapping[str, Labels]], drafts: Mapping[str, Labels],
) -> dict[str, Any]:
    """Per split: what was labelled, each model's agreement with it, and how Claude's drafts held up."""
    out: dict[str, Any] = {"rubric_version": RUBRIC_VERSION, "caveat": CAVEAT}
    for split in SPLITS:
        in_split = [e for e in examples if e.split == split]
        usable = [e for e in in_split if e.status != "rejected"]
        owned = [e for e in usable if e.human is not None]
        current = [e for e in owned if e.rubric_version == RUBRIC_VERSION]
        part: dict[str, Any] = {
            "total": len(usable), "labelled": len(current), "rejected": len(in_split) - len(usable),
            "skipped_other_rubric": len(owned) - len(current), "blind": sum(e.blind for e in current),
            "origins": dict(sorted(Counter(e.label_origin for e in current).items())),
            "against_owner": _against(current, models),
        }
        # The built negatives are easy to reject and lift kappa, so real answers are also shown alone.
        real = [e for e in current if e.kind == "real"]
        part["real"] = {"labelled": len(real), "against_owner": _against(real, models)}
        # Claude drafted under the older code rule, so this is a record of the drafting, not of the judge.
        blind = [(e.human, drafts[e.id]) for e in current if e.blind and e.id in drafts]
        if blind:
            part["blind_against_claude_drafts"] = {"n": len(blind)} | {
                m: {"agreement": sum(getattr(h, m) == getattr(d, m) for h, d in blind) / len(blind)} for m in METRICS
            }
        shown = [e for e in current if e.label_origin in ("human_reviewed", "human_corrected")]
        if shown:
            part["corrected_when_draft_shown"] = {
                "corrected": sum(e.label_origin == "human_corrected" for e in shown), "shown": len(shown),
            }
        out[split] = part
    return out


def _figure_lines(against: Mapping[str, Any]) -> list[str]:
    out = []
    for name, figures in against.items():
        for m in METRICS:
            if m in figures:
                a = figures[m]
                kappa = f"kappa not informative ({a['kappa_note']})" if "kappa_note" in a else f"kappa {a['kappa']} {a['kappa_ci']}"
                out.append(f"  {name:<8} {m:<12} n={a['n']} agreement {a['agreement']:.2f}, {kappa}, "
                           f"says yes {a['judge_true_rate']:.2f}, you {a['human_true_rate']:.2f}")
    return out


def _lines(result: Mapping[str, Any]) -> list[str]:
    out = [result["caveat"]]
    for split in ("test", "dev"):
        part = result[split]
        out.append(f"{split}: {part['labelled']} of {part['total']} labelled ({part['blind']} blind)")
        if part["skipped_other_rubric"]:
            out.append(f"  left out, labelled under another rubric: {part['skipped_other_rubric']}")
        out += _figure_lines(part["against_owner"])
        if part["real"]["labelled"]:
            out.append(f"{split}, real answers only: {part['real']['labelled']}")
            out += _figure_lines(part["real"]["against_owner"])
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m evals.judge.owner_report", description="Compare the owner's labels with the models'.")
    parser.add_argument("--examples", type=Path, default=V0 / "examples.jsonl")
    parser.add_argument("--out", type=Path, help="also write the figures as JSON")
    args = parser.parse_args(argv)

    examples = read_examples(args.examples)
    if not any(e.human for e in examples):
        print("no owner labels yet")
        return 0
    models = {"judge": stored_labels(V0, "", pattern=JUDGE_FILE)}
    models |= {name: stored_labels(V0, stem) for name, stem in REFERENCES.items()}
    drafts = {i: Labels(**{m: d[m] for m in METRICS}) for i, d in json.loads((V0 / "drafts.json").read_text(encoding="utf-8")).items()}
    drafts |= {e.id: e.draft for e in examples if e.draft is not None}
    result = owner_report(examples, models, drafts)
    print("\n".join(_lines(result)))
    if args.out:
        args.out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8", newline="\n")
        print(f"-> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
