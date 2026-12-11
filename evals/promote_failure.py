"""Turn thumbs-down ratings from the live demo into golden-set candidates (P6).

Reads ratings from the Qdrant Cloud collection `feedback-v1` (written by POST /feedback)
and appends new thumbs-down answers to `evals/golden/candidates.jsonl`. Each candidate
keeps the redacted question, the answer, what was retrieved and cited, and an empty
`gold` list. The owner reviews each one: labels gold sections (or marks it unanswerable),
picks a split, and moves accepted items into the next golden version. Nothing here
writes to the golden set itself, and no label is drafted by a model.

The candidates file holds visitor text (redaction is best effort), so it is git-ignored
and stays local; only items the owner has reviewed and rewritten enter the public golden
set. Reading may create the `rating` payload index that Qdrant Cloud needs for filtering.

Usage: python -m evals.promote_failure --env-file .env [--out PATH] [--golden PATH]
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from evals.golden.schema import DEV_ONLY_QUESTIONS
from rag.generate import ABSTAIN_TEXT

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "evals" / "golden" / "candidates.jsonl"
DEFAULT_GOLDEN = ROOT / "evals" / "golden" / "v0" / "items.jsonl"
COLLECTION = "feedback-v1"
PLACEHOLDERS = ("[email]", "[phone]", "[number]", "[ip]", "[secret]")


def norm(question: str) -> str:
    return " ".join(question.lower().split())


def candidates(records: Iterable[dict[str, Any]], *, existing_ids: set[str], golden_questions: set[str]) -> list[dict[str, Any]]:
    """New thumbs-down records as review candidates, oldest first. Skips ratings already
    exported and questions the golden set already has (case and spacing ignored)."""
    out = []
    seen = set(golden_questions)
    for r in sorted(records, key=lambda r: r.get("created_at", "")):
        if r.get("access", "public") != "public" or r.get("rating") != "down" or r["answer_id"] in existing_ids or norm(r["question"]) in seen:
            continue
        seen.add(norm(r["question"]))
        out.append({
            "feedback_id": r["answer_id"],
            "question": r["question"],
            "answer": r.get("answer", ""),
            "retrieved": r.get("retrieved", []),
            "cited": r.get("cited", []),
            "retrieval": r.get("retrieval", ""),
            "model": r.get("model", ""),
            "commit": r.get("commit", ""),
            "rated_at": r.get("created_at", ""),
            "abstained": r.get("answer", "").strip() == ABSTAIN_TEXT,
            "redacted": any(p in r["question"] for p in PLACEHOLDERS),
            "dev_only": norm(r["question"]) in {norm(q) for q in DEV_ONLY_QUESTIONS},  # never the test split
            "gold": [],
            "status": "draft",
            "label_origin": "human_written",  # the owner writes the gold; no model drafts it
        })
    return out


def fetch_feedback(client: Any, *, rating: str = "down", page: int = 256) -> list[dict[str, Any]]:
    from qdrant_client import models

    from backend.feedback import ensure_collection

    if not client.collection_exists(COLLECTION):
        return []
    ensure_collection(client, COLLECTION)  # the filter below needs the rating index on Qdrant Cloud
    flt = models.Filter(must=[models.FieldCondition(key="rating", match=models.MatchValue(value=rating))])
    records, offset = [], None
    while True:
        points, offset = client.scroll(COLLECTION, scroll_filter=flt, limit=page, offset=offset, with_payload=True)
        records.extend(p.payload for p in points)
        if offset is None:
            return records


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main(argv: list[str] | None = None, *, records: list[dict[str, Any]] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Append thumbs-down answers to the golden-set candidates file.")
    parser.add_argument("--env-file", type=Path, help="read QDRANT_URL and QDRANT_API_KEY from this file (e.g. .env)")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--golden", type=Path, default=DEFAULT_GOLDEN)
    args = parser.parse_args(argv)

    if records is None:
        from rag.config import Settings
        from rag.qdrant_index import load_env_file
        from rag.qdrant_store import describe_target, open_client

        load_env_file(args.env_file)
        settings = Settings.from_env()
        if not settings.qdrant_url:
            print("QDRANT_URL is not set (pass --env-file .env)", file=sys.stderr)
            return 1
        try:
            records = fetch_feedback(open_client(settings))
        except Exception as e:  # the message may echo request details; print only its type
            print(f"{describe_target(settings)}: feedback unreachable ({type(e).__name__})", file=sys.stderr)
            return 1

    existing = {c["feedback_id"] for c in _read_jsonl(args.out)}
    golden = {norm(item["question"]) for item in _read_jsonl(args.golden)}
    new = candidates(records, existing_ids=existing, golden_questions=golden)
    if new:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("a", encoding="utf-8", newline="\n") as f:
            for c in new:
                f.write(json.dumps(c, ensure_ascii=False) + "\n")
    print(f"{len(records)} thumbs-down ratings, {len(new)} new candidates in {args.out.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
