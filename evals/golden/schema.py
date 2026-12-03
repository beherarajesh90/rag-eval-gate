"""Golden items: one JSON object per line in a versioned file (evals/golden/v0/items.jsonl).

Gold is section-level, (source, anchor) pairs (D5). A single-hop item lists every
section that answers it, any of which counts; a multi-hop item lists the sections that
must all be found. Labels record where they came from (D12, D18).
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections.abc import Iterable
from dataclasses import asdict, dataclass, fields
from pathlib import Path

from rag.types import Chunk

CATEGORIES = ("single-hop", "multi-hop", "unanswerable")
PHRASINGS = ("doc", "paraphrase")
SPLITS = ("dev", "test")
STATUSES = ("draft", "accepted", "rejected")
ORIGINS = ("llm_drafted", "llm_reviewed", "llm_corrected", "human_reviewed", "human_corrected", "human_written")

# Retrieval was tuned in P0 on these (tests/test_retrieval_smoke.py): dev-only.
DEV_ONLY_QUESTIONS = (
    "How do I declare a path parameter?",
    "How do I use query parameters?",
    "How do I enable CORS?",
    "How do I run background tasks after returning a response?",
    "How do I set the response status code?",
)


@dataclass(frozen=True)
class GoldRef:
    source: str
    anchor: str

    def __str__(self) -> str:
        return f"{self.source}#{self.anchor}"


@dataclass(frozen=True)
class GoldenItem:
    id: str
    category: str
    question: str
    gold: tuple[GoldRef, ...]
    phrasing: str
    split: str
    label_origin: str
    drafted_by: str
    docs_version: str
    reviewed_by: str = ""
    review_note: str = ""
    status: str = "draft"


def _to_json(item: GoldenItem) -> str:
    d = asdict(item)
    d["gold"] = [[g.source, g.anchor] for g in item.gold]
    return json.dumps({f.name: d[f.name] for f in fields(GoldenItem)}, ensure_ascii=False)


def _from_json(line: str) -> GoldenItem:
    d = json.loads(line)
    d["gold"] = tuple(GoldRef(s, a) for s, a in d["gold"])
    return GoldenItem(**d)


def read_items(path: Path) -> list[GoldenItem]:
    with path.open(encoding="utf-8") as f:
        return [_from_json(line) for line in f if line.strip()]


def write_items(items: Iterable[GoldenItem], path: Path) -> None:
    """Atomic: a temp file in the same directory replaces the target, so an interrupted
    write never leaves a half-written file."""
    text = "".join(_to_json(i) + "\n" for i in items)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def corpus_sections(chunks: Iterable[Chunk]) -> set[tuple[str, str]]:
    return {(c.source, c.anchor) for c in chunks}


def validate(items: Iterable[GoldenItem], sections: set[tuple[str, str]]) -> list[str]:
    problems: list[str] = []
    seen: set[str] = set()
    for it in items:
        p = problems.append
        if it.id in seen:
            p(f"{it.id}: duplicate id")
        seen.add(it.id)
        for name, value, allowed in (
            ("category", it.category, CATEGORIES),
            ("phrasing", it.phrasing, PHRASINGS),
            ("split", it.split, SPLITS),
            ("label_origin", it.label_origin, ORIGINS),
            ("status", it.status, STATUSES),
        ):
            if value not in allowed:
                p(f"{it.id}: unknown {name} {value!r}")
        if not it.question.strip():
            p(f"{it.id}: empty question")
        distinct = set(it.gold)
        if it.category == "single-hop" and not it.gold:
            p(f"{it.id}: single-hop needs at least 1 gold section")
        if it.category == "multi-hop":
            if len(distinct) < 2 or len(distinct) != len(it.gold):
                p(f"{it.id}: multi-hop needs at least 2 different gold sections")
            elif len({g.source for g in distinct}) < 2:
                p(f"{it.id}: multi-hop gold must span at least 2 pages")
        if it.category == "unanswerable" and it.gold:
            p(f"{it.id}: unanswerable must have no gold")
        for g in it.gold:
            if (g.source, g.anchor) not in sections:
                p(f"{it.id}: unknown gold {g}")
    return problems


def assign_split(primary_source: str) -> str:
    return "dev" if hashlib.sha256(primary_source.encode("utf-8")).digest()[0] % 2 == 0 else "test"


def _norm(q: str) -> str:
    return " ".join(q.lower().split())


def split_problems(items: Iterable[GoldenItem], dev_only: Iterable[str]) -> list[str]:
    items = list(items)
    banned = {_norm(q) for q in dev_only}
    problems = [f"{it.id}: dev-only question on the test split" for it in items if it.split == "test" and _norm(it.question) in banned]
    page_splits: dict[str, set[str]] = {}
    for it in items:
        for g in it.gold:
            page_splits.setdefault(g.source, set()).add(it.split)
    problems += [f"{src}: gold page on both splits" for src, s in sorted(page_splits.items()) if len(s) > 1]
    return problems
