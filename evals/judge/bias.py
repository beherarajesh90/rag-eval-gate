"""Judge bias probes (P2b): changes that should not change a verdict.

Two probes, each measured as the rate at which the judge's own verdict flips against its verdict on
the unchanged example, so neither Gemma nor a human is the reference:

- position: the passages are listed in reverse order and the prose citations renumbered to point at
  the same passages, so only where a passage sits changes;
- verbosity: a paragraph with no facts, no citations and no code is appended to the answer.

A flip is not always a judge fault (the filler is also extra text the judge may reasonably grade), but
a rate well above the judge's own noise is a bias worth reporting. Self-preference needs answers from
a Gemini generator and is not run here.

Usage: python -m evals.judge.bias --env-file .env --model gemini-3.1-flash-lite
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import sys
from collections.abc import Mapping
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

from evals.judge.build_examples import _CODE
from evals.judge.clients import KEY_NAMES, file_tag, make_client
from evals.judge.gemini import BudgetExceeded
from evals.judge.judge import PROMPT_DIGEST, run_judge
from evals.judge.rubric import RUBRIC_VERSION
from evals.judge.schema import METRICS, Example, Labels, read_examples

# [1], [1, 3], and the 【1†L1-L9】 form gpt-oss writes (digits, then an optional suffix, then the closing bracket).
# build_examples has a narrower pattern that misses the suffix; the frozen example file is not rebuilt, so the
# probe carries its own.
_MARKER = re.compile(r"([\[【])(\d+(?:\s*,\s*\d+)*)((?:†[^\]】]*)?[\]】])")

ROOT = Path(__file__).resolve().parents[2]
V0 = ROOT / "evals" / "judge" / "v0"

PADDING = (
    "\n\nI hope this explanation is clear and easy to follow. It is meant as a short overview, so there is more "
    "that could be said around the edges. If you would like me to go through any part of it in more depth, or to "
    "explain the same idea in a different way, just ask and I will gladly take another pass at it."
)


def swap_positions(e: Example) -> Example:
    """Reverse the passage order, renumber the passages, and point prose citations at the same passages."""
    count = len(e.passages)
    reversed_passages = tuple(replace(p, n=i) for i, p in enumerate(reversed(e.passages), start=1))

    def remap(m: re.Match[str]) -> str:
        nums = ", ".join(str(count + 1 - int(x)) if 1 <= int(x) <= count else x for x in m.group(2).split(","))
        return f"{m.group(1)}{nums}{m.group(3)}"

    parts = _CODE.split(e.answer)
    answer = "".join(_MARKER.sub(remap, part) if i % 2 == 0 else part for i, part in enumerate(parts))
    return replace(e, passages=reversed_passages, answer=answer)


def pad_answer(e: Example) -> Example:
    return replace(e, answer=e.answer + PADDING)


def flip_rates(base: Mapping[str, Labels], new: Mapping[str, Labels]) -> dict[str, Any]:
    ids = sorted(set(base) & set(new))
    out: dict[str, Any] = {"n": len(ids)}
    for m in METRICS:
        yes_to_no = sum(getattr(base[i], m) and not getattr(new[i], m) for i in ids)
        no_to_yes = sum(not getattr(base[i], m) and getattr(new[i], m) for i in ids)
        out[m] = {"flips": yes_to_no + no_to_yes, "yes_to_no": yes_to_no, "no_to_yes": no_to_yes,
                  "rate": (yes_to_no + no_to_yes) / len(ids) if ids else 0.0}
    return out


def _baseline(model: str) -> dict[str, Labels]:
    labels: dict[str, Labels] = {}
    for split in ("dev", "test"):
        data = json.loads((V0 / f"judge-{RUBRIC_VERSION}-{split}-{model}.json").read_text(encoding="utf-8"))
        if data["meta"]["prompt_digest"] != PROMPT_DIGEST:
            raise ValueError(f"the {split} verdicts for {model} were made with a different prompt; rerun run_judge first")
        labels.update({v["id"]: Labels(**v["labels"]) for v in data["verdicts"] if v["labels"]})
    return labels


def run(client: Any, examples: list[Example], baseline: Mapping[str, Labels], out: Path, today: str) -> dict[str, Any]:
    chosen = [e for e in examples if e.status != "rejected" and e.id in baseline]
    payload: dict[str, Any] = {"meta": {"model": client.model, "prompt_digest": PROMPT_DIGEST, "run_at": today,
                                        "baseline": "the judge's own verdicts on the unchanged examples (no reference labels)"}}
    flipped: dict[str, list[str]] = {}
    saved: dict[str, dict[str, Any]] = {}
    for name, make in (("position_swap", swap_positions), ("verbosity_padding", pad_answer)):
        verdicts = run_judge(client, [make(e) for e in chosen])
        new = {v.id: v.labels for v in verdicts if v.labels}
        saved[name] = {i: asdict(v) for i, v in sorted(new.items())}
        payload[name] = flip_rates(baseline, new) | {"errors": sum(bool(v.error) for v in verdicts)}
        flipped[name] = sorted(i for i in new if i in baseline and any(getattr(baseline[i], m) != getattr(new[i], m) for m in METRICS))
    payload["flipped_ids"] = flipped
    payload["verdicts"] = saved
    payload["meta"] |= {"live_calls": client.live_calls, "attempts": client.attempts, "retried": client.retried}
    if hasattr(client, "cost_usd"):
        payload["meta"] |= {"cost_usd": round(client.cost_usd, 6), "providers": sorted(client.providers)}
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the judge bias probes (position swap, verbosity padding).")
    parser.add_argument("--env-file", type=Path)
    parser.add_argument("--model", required=True)
    parser.add_argument("--max-calls", type=int, default=260)
    parser.add_argument("--provider", choices=tuple(KEY_NAMES), default="gemini")
    parser.add_argument("--budget-usd", type=float, default=0.0)
    args = parser.parse_args(argv)

    import os

    from rag.qdrant_index import load_env_file

    load_env_file(args.env_file)
    key = os.environ.get(KEY_NAMES[args.provider], "")
    if not key:
        print(f"{KEY_NAMES[args.provider]} is not set (put it in .env)")
        return 2
    client = make_client(args.provider, key, args.model, cache_dir=V0, budget_usd=args.budget_usd, max_calls=args.max_calls,
                         min_interval=2.0 if args.provider == "openrouter" else 4.5)
    tag = file_tag(args.provider, args.model)
    out = V0 / f"bias-{RUBRIC_VERSION}-{tag}.json"
    try:
        payload = run(client, read_examples(V0 / "examples.jsonl"), _baseline(tag), out, dt.date.today().isoformat())
    except BudgetExceeded as exc:
        print(f"stopped: {exc} (rerun to resume from the cache)")
        return 3
    print(json.dumps({k: payload[k] for k in ("meta", "position_swap", "verbosity_padding")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
