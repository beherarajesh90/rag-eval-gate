"""Run the judge over the examples of one split and write the verdicts (P2b).

Usage: python -m evals.judge.run_judge --env-file .env --split dev --model gemini-3.1-flash-lite [--limit N]

Agreement is computed against the owner's labels only. Until they exist the file says so and
reports none: Claude's drafts are never the reference.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

from evals.judge.calibrate import report
from evals.judge.gemini import BudgetExceeded, GeminiClient, JudgeCache
from evals.judge.judge import PROMPT_DIGEST, run_judge
from evals.judge.rubric import RUBRIC_VERSION
from evals.judge.schema import Example, Labels, read_examples

ROOT = Path(__file__).resolve().parents[2]
V0 = ROOT / "evals" / "judge" / "v0"


def run(
    client: Any, examples: list[Example], split: str, out: Path, today: str,
    reference: dict[str, Labels] | None = None, reference_name: str = "",
) -> dict[str, Any]:
    chosen = [e for e in examples if e.split == split and e.status != "rejected"]
    verdicts = run_judge(client, chosen)
    agreement = report(chosen, verdicts, reference)
    labelled = agreement["n"] > 0
    if reference is not None:
        reference_text = reference_name or "an explicit reference"
    else:
        reference_text = "owner labels" if labelled else "none: no owner labels yet"
    payload = {
        "meta": {
            "model": client.model, "prompt_digest": PROMPT_DIGEST, "split": split, "run_at": today,
            "reference": reference_text,
            "live_calls": client.live_calls, "attempts": client.attempts, "retried": client.retried,
            "cache_hits": client.cache_hits,
            "tokens_in": client.tokens_in, "tokens_out": client.tokens_out,
            "errors": sum(bool(v.error) for v in verdicts), "inconsistent": sum(v.inconsistent for v in verdicts),
        },
        "agreement": agreement,
        "verdicts": [{**{k: v for k, v in asdict(x).items() if k != "labels"}, "labels": asdict(x.labels) if x.labels else None} for x in verdicts],
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Judge the examples of one split with Gemini.")
    parser.add_argument("--env-file", type=Path)
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    parser.add_argument("--model", required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--max-calls", type=int, default=120, help="stop before more live calls than this (daily limit is 500)")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--reference", choices=("owner", "gemma"), default="owner",
                        help="what to measure agreement against: the owner's labels, or Gemma's frozen LLM labels (D21)")
    parser.add_argument("--min-interval", type=float, default=4.5, help="seconds between live calls (Gemma's 16K tokens a minute needs about 9)")
    args = parser.parse_args(argv)

    import os

    from rag.qdrant_index import load_env_file

    load_env_file(args.env_file)
    key = os.environ.get("GEMINI_API_KEY", "")
    if not key:
        print("GEMINI_API_KEY is not set (put it in .env)")
        return 2
    client = GeminiClient(api_key=key, model=args.model, cache=JudgeCache(V0 / "judge-cache.jsonl"), max_calls=args.max_calls,
                          min_interval=args.min_interval, retries=3)
    examples = [e for e in read_examples(V0 / "examples.jsonl") if e.split == args.split][: args.limit]
    out = args.out or V0 / f"judge-{RUBRIC_VERSION}-{args.split}-{args.model}.json"
    reference, reference_name = None, ""
    if args.reference == "gemma":
        from evals.judge.compare_labels import gemma_labels

        raw, _, digest = gemma_labels()
        reference = {i: Labels(**v) for i, v in raw.items()}
        reference_name = f"Gemma 4 31B labels (LLM labels, no human review; rubric {RUBRIC_VERSION}, labelled with prompt {digest[:7]})"
    try:
        payload = run(client, examples, args.split, out, dt.date.today().isoformat(), reference, reference_name)
    except BudgetExceeded as exc:
        print(f"stopped: {exc}")
        return 3
    print(json.dumps(payload["meta"], indent=1))
    print(f"-> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
