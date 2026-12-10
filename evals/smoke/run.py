"""Answer and judge the dev questions, from the committed caches where nothing changed (D25).

Usage: python -m evals.smoke.run --out evals/smoke/latest.json [--env-file .env]

With no change to retrieval, the prompts or the models, every reply is cached and no key is
needed. CI only replays (`--max-calls 0`): a change misses the cache, its items are "not run"
and the gate fails until the author runs this locally with keys (`--env-file .env`), which
calls Groq and Gemini under the cap, and commits the new rows in `evals/smoke/cache/`.

Only the dev split runs: the test split stays out of anything that is tuned against.
Unanswerable questions are scored on abstention by rule; an abstention on an answerable
question is wrong without asking the judge.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import sys
from collections.abc import Iterable
from dataclasses import replace
from pathlib import Path
from typing import Any

from evals.generation import run_item
from evals.golden.schema import GoldenItem, read_items
from evals.judge.build_examples import real_example, rebuild_passages, reference_for
from evals.judge.gemini import BudgetExceeded, GeminiClient, JudgeCache, JudgeClient
from evals.judge.judge import PROMPT_DIGEST, judge_example
from evals.smoke.generator import CachedGenerator
from rag.config import Settings
from rag.generate import SYSTEM_PROMPT
from rag.llm import generation_params
from rag.types import Chunk

ROOT = Path(__file__).resolve().parents[2]
ITEMS_PATH = ROOT / "evals" / "golden" / "v0" / "items.jsonl"
CACHE_DIR = ROOT / "evals" / "smoke" / "cache"
JUDGE_MODEL = "gemini-3.1-flash-lite"
JUDGED = ("correct", "faithful", "citations_ok")
RULED = ("answered", "gold_in_context", "cites_gold", "valid_citations")


def smoke_settings() -> Settings:
    """Model, `top_k` and paths come from the code, so a change to them is a reviewed change and a
    local `.env` cannot write cache rows that CI never looks up. Only where the model files are
    cached comes from the environment."""
    return replace(Settings(), model_cache_dir=os.environ.get("MODEL_CACHE_DIR") or Settings().model_cache_dir)


def score(item: GoldenItem, retriever: Any, generator: Any, judge: JudgeClient, chunks: Iterable[Chunk], k: int) -> dict[str, Any]:
    out = {"id": item.id, "category": item.category}
    row = run_item(item, retriever, generator, k)
    if row["status"] != "ok":
        return out | {"status": "not run", "reason": row["reason"]}
    s = row["scores"]
    metrics: dict[str, bool | None] = dict.fromkeys((*RULED, "abstained", *JUDGED))
    if item.category == "unanswerable":
        return out | {"status": "ok", "metrics": metrics | {"abstained": s["abstained"]}}
    metrics |= {m: s[m] for m in RULED}
    if not s["answered"]:
        return out | {"status": "ok", "metrics": metrics | {"correct": False, "valid_citations": None}}
    example = real_example(item, row["answer"], rebuild_passages(item, row, retriever, k), reference_for(item, chunks))
    try:
        verdict = judge_example(judge, example)
    except BudgetExceeded as exc:
        return out | {"status": "not run", "reason": f"judge: answer not cached and no live call allowed ({exc})"}
    if verdict.labels is None:
        return out | {"status": "not run", "reason": f"judge: {verdict.error}"}
    metrics |= {m: getattr(verdict.labels, m) for m in JUDGED}
    return out | {"status": "ok", "metrics": metrics}


def run(items: list[GoldenItem], retriever: Any, generator: Any, judge: JudgeClient, chunks: list[Chunk], k: int) -> list[dict[str, Any]]:
    return [score(i, retriever, generator, judge, chunks, k) for i in items if i.split == "dev" and i.status != "rejected"]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m evals.smoke.run", description="Answer and judge the dev questions.")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--env-file", type=Path, help="read GROQ_API_KEY and GEMINI_API_KEY from this file")
    parser.add_argument("--max-calls", type=int, default=80, help="live calls allowed to each model; 0 replays only")
    parser.add_argument("--generator-cache", type=Path, default=CACHE_DIR / "generator.jsonl")
    parser.add_argument("--judge-cache", type=Path, default=CACHE_DIR / "judge.jsonl")
    args = parser.parse_args(argv)

    from evals.run_retrieval import served_systems
    from rag.build_chunks import chunk_digest, read_chunks
    from rag.llm import GroqClient
    from rag.qdrant_index import load_env_file

    load_env_file(args.env_file)
    settings = smoke_settings()
    groq_key, gemini_key = os.environ.get("GROQ_API_KEY", ""), os.environ.get("GEMINI_API_KEY", "")
    params = generation_params(settings.generator_model)
    live = GroqClient(api_key=groq_key, model=settings.generator_model) if groq_key else None
    generator = CachedGenerator(live, params, JudgeCache(args.generator_cache), args.max_calls)
    judge = GeminiClient(gemini_key, JUDGE_MODEL, cache=JudgeCache(args.judge_cache),
                         max_calls=args.max_calls if gemini_key else 0, retries=3)
    chunks = read_chunks(Path(settings.chunks_path))
    retriever = served_systems(settings, ["served"])["served"]
    rows = run(read_items(ITEMS_PATH), retriever, generator, judge, chunks, settings.top_k)
    meta = {
        "generator": params,
        "prompt_digest": hashlib.sha256(SYSTEM_PROMPT.encode("utf-8")).hexdigest(),
        "chunks_digest": chunk_digest(chunks),
        "top_k": settings.top_k,
        "judge_model": JUDGE_MODEL,
        "judge_route": "gemini",
        "judge_prompt_digest": PROMPT_DIGEST,
        "split": "dev",
        "run_at": dt.date.today().isoformat(),
        "live_calls": {"generator": generator.live_calls, "judge": judge.live_calls},
        "cache_hits": {"generator": generator.cache_hits, "judge": judge.cache_hits},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"meta": meta, "per_question": rows}, indent=1) + "\n", encoding="utf-8", newline="\n")
    not_run = [r["id"] for r in rows if r["status"] != "ok"]
    print(f"{len(rows)} items, live calls {meta['live_calls']}, cache hits {meta['cache_hits']}, {len(not_run)} not run -> {args.out}")
    return 2 if not_run else 0


if __name__ == "__main__":
    sys.exit(main())
