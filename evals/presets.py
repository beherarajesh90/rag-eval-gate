"""Saved answers for the homepage example questions (P4).

The example buttons are the most clicked questions, and the free backend is often asleep
when a visitor arrives. This script answers each example once with the production
pipeline (dense retrieval from Qdrant Cloud, the served Groq model and prompt) and writes
the raw events to `frontend/src/data/preset-answers.json`. The page shows them at once,
labelled as saved, without a network call or any demo quota. Live questions are unchanged.

It refuses to write anything if dense retrieval is not ready (BM25 answers would not be
what the site serves), or if any answer errors, abstains or cites nothing. A test fails
when chunks, prompt, model or context settings change; then regenerate:

    python -m evals.presets --env-file .env      (needs GROQ_API_KEY and QDRANT_URL)

The questions are dev-only (`evals/golden/schema.py`), so the saved answers never touch
the held-out test split.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

from rag.generate import ABSTAIN_TEXT, MAX_CONTEXT_TOKENS, SYSTEM_PROMPT
from rag.pipeline import Retriever, answer_stream

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "frontend" / "src" / "data" / "preset-answers.json"
PRESET_QUESTIONS = (
    "How do I set the response status code?",
    "How do I enable CORS?",
    "How do I run background tasks after returning a response?",
)
SERVED_RETRIEVAL = "dense"
READY_TIMEOUT_S = 180


class PresetError(RuntimeError):
    pass


def current_meta(settings: Any) -> dict[str, Any]:
    """Everything a saved answer depends on, besides the date and commit it was made at."""
    from rag.build_chunks import chunk_digest, read_chunks

    return {
        "model": settings.generator_model,
        "retrieval": SERVED_RETRIEVAL,
        "top_k": settings.top_k,
        "max_context_tokens": MAX_CONTEXT_TOKENS,
        "prompt_digest": hashlib.sha256(SYSTEM_PROMPT.encode("utf-8")).hexdigest(),
        "chunks_digest": chunk_digest(read_chunks(ROOT / "data" / "chunks.jsonl")),
    }


def build_entry(question: str, retriever: Retriever, llm: Any, k: int) -> dict[str, Any]:
    entry: dict[str, Any] = {"question": question, "citations": [], "answer": "", "cited": []}
    parts: list[str] = []
    for event in answer_stream(question, None, retriever, llm, k):
        kind = event["type"]
        if kind == "error":
            raise PresetError(f"{question!r}: {event['message']}")
        if kind == "citations":
            entry["citations"] = event["items"]
        elif kind == "token":
            parts.append(event["text"])
        elif kind == "cited":
            entry["cited"] = list(event["ns"])
    entry["answer"] = "".join(parts)
    if entry["answer"].strip() == ABSTAIN_TEXT:
        raise PresetError(f"{question!r}: the system abstained")
    if not entry["cited"]:
        raise PresetError(f"{question!r}: the answer cites no passage")
    return entry


def _wait_for_dense(retriever: Any, timeout: float = READY_TIMEOUT_S) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        status = retriever.status()
        if status.get("retrieval") == SERVED_RETRIEVAL:
            return
        if status.get("dense") == "off":
            raise PresetError(f"dense retrieval is off: {status.get('reason', '')}")
        time.sleep(1)
    raise PresetError(f"dense retrieval not ready after {timeout:.0f} s")


def _git_head() -> str:
    out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True)
    return out.stdout.strip()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Save answers for the homepage example questions.")
    parser.add_argument("--env-file", type=Path, help="read GROQ_API_KEY, QDRANT_URL and QDRANT_API_KEY from this file")
    parser.add_argument("--out", type=Path, default=TARGET)
    args = parser.parse_args(argv)

    from backend.app import _retriever
    from rag.bm25 import BM25Index
    from rag.config import Settings
    from rag.llm import GroqClient
    from rag.qdrant_index import load_env_file

    load_env_file(args.env_file)
    settings = replace(Settings.from_env(), retrieval=SERVED_RETRIEVAL)
    if not settings.qdrant_url:
        print("QDRANT_URL is not set (pass --env-file .env): saved answers must use the served dense retrieval", file=sys.stderr)
        return 1
    llm = GroqClient(api_key=settings.require_llm_key(), model=settings.generator_model)
    retriever = _retriever(settings, BM25Index.load(Path(settings.index_dir)))
    try:
        _wait_for_dense(retriever)
        answers = [build_entry(q, retriever, llm, settings.top_k) for q in PRESET_QUESTIONS]
    except PresetError as e:
        print(f"nothing written: {e}", file=sys.stderr)
        return 1
    meta = {**current_meta(settings), "generated_at": dt.date.today().isoformat(), "commit": _git_head()}
    args.out.write_text(json.dumps({"meta": meta, "answers": answers}, ensure_ascii=False, indent=1) + "\n",
                        encoding="utf-8", newline="\n")
    print(f"wrote {len(answers)} saved answers to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
