"""The judge's run-to-run noise: send the unchanged prompts again and count verdicts that differ.

Temperature 0 does not guarantee identical replies, so a flip rate from the bias probes means nothing
until it is read against this floor. Nothing is read from or written to the judge cache: a cached reply would
report zero noise, and writing would replace the replies behind the committed result files.

A run that stops part way (call cap, rate limit, outage) keeps its replies in a resume file of its
own, so a rerun asks only for the rest. The file is removed once every answer has a verdict, so the
next noise run asks again.

Usage: python -m evals.judge.noise --env-file .env --model gemini-3.1-flash-lite
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from collections.abc import Mapping
from dataclasses import asdict
from pathlib import Path
from typing import Any

from evals.judge.bias import V0, _baseline, flip_rates
from evals.judge.clients import KEY_NAMES, file_tag, make_client
from evals.judge.gemini import BudgetExceeded, GeminiClient, JudgeCache
from evals.judge.judge import PROMPT_DIGEST, run_judge
from evals.judge.rubric import RUBRIC_VERSION
from evals.judge.schema import METRICS, Example, Labels, read_examples


def resume_path(tag: str) -> Path:
    return V0 / f"judge-cache-noise-{RUBRIC_VERSION}-{tag}.jsonl"


def build_client(
    api_key: str, model: str, max_calls: int, provider: str = "gemini", budget_usd: float = 0.0, resume: Path | None = None,
) -> GeminiClient:
    options: dict[str, Any] = {} if resume is None else {"cache": JudgeCache(resume)}
    return make_client(provider, api_key, model, cache_dir=V0, cached=False, budget_usd=budget_usd, max_calls=max_calls,
                       min_interval=2.0 if provider == "openrouter" else 4.5, **options)


def run(
    client: Any, examples: list[Example], baseline: Mapping[str, Labels], out: Path, today: str, resume: Path | None = None,
) -> dict[str, Any]:
    chosen = [e for e in examples if e.status != "rejected" and e.id in baseline]
    verdicts = run_judge(client, chosen)
    new = {v.id: v.labels for v in verdicts if v.labels}
    payload = {
        "meta": {"model": client.model, "prompt_digest": PROMPT_DIGEST, "run_at": today,
                 "complete": len(new) == len(chosen), "resumed_replies": client.cache_hits,
                 "live_calls": client.live_calls, "attempts": client.attempts, "retried": client.retried,
                 "errors": sum(bool(v.error) for v in verdicts)},
        "noise": flip_rates(baseline, new),
        "verdicts": {i: asdict(v) for i, v in sorted(new.items())},
        "flipped_ids": sorted(i for i in new if any(getattr(baseline[i], m) != getattr(new[i], m) for m in METRICS)),
    }
    if hasattr(client, "cost_usd"):
        payload["meta"] |= {"cost_usd": round(client.cost_usd, 6), "providers": sorted(client.providers)}
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    if resume is not None and payload["meta"]["complete"]:
        resume.unlink(missing_ok=True)
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Measure the judge's run-to-run noise.")
    parser.add_argument("--env-file", type=Path)
    parser.add_argument("--model", required=True)
    parser.add_argument("--max-calls", type=int, default=140)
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
    tag = file_tag(args.provider, args.model)
    out = V0 / f"noise-{RUBRIC_VERSION}-{tag}.json"
    resume = resume_path(tag)
    try:
        client = build_client(key, args.model, args.max_calls, args.provider, args.budget_usd, resume)
        payload = run(client, read_examples(V0 / "examples.jsonl"), _baseline(tag), out, dt.date.today().isoformat(), resume)
    except BudgetExceeded as exc:
        print(f"stopped: {exc} (rerun to resume)")
        return 3
    print(json.dumps({"meta": payload["meta"], "noise": payload["noise"]}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
