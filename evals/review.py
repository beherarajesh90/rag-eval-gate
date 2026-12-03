"""Review golden items one at a time: accept, add pooled sections, edit, reject.

Usage: python -m evals.review evals/golden/v0/items.jsonl

Each decision is written to disk at once (atomically), so quitting or crashing loses
nothing and a rerun resumes at the first item still marked draft. The pool lists other
sections that BM25 and dense search return for the question, so the reviewer can add
every section that also answers it instead of approving one section blind.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

from evals.golden.schema import GoldenItem, GoldRef, corpus_sections, read_items, validate, write_items
from rag.types import Chunk

PROMPT = "[a]ccept  [+N ...] add pooled  [e]dit  [r]eject  [s]kip  [q]uit: "


def _section_texts(chunks: list[Chunk]) -> dict[GoldRef, tuple[tuple[str, ...], str]]:
    out: dict[GoldRef, tuple[tuple[str, ...], list[str]]] = {}
    for c in chunks:
        out.setdefault(GoldRef(c.source, c.anchor), (c.heading_path, []))[1].append(c.text)
    return {ref: (path, "\n".join(texts)) for ref, (path, texts) in out.items()}


def _pool(item: GoldenItem, pool: Callable[[str], list[Chunk]]) -> list[GoldRef]:
    refs: list[GoldRef] = []
    for c in pool(item.question):
        ref = GoldRef(c.source, c.anchor)
        if ref not in item.gold and ref not in refs:
            refs.append(ref)
    return refs


def _describe(item: GoldenItem, texts, pooled: list[GoldRef]) -> str:
    lines = [f"--- {item.id} [{item.category}, {item.phrasing}, {item.split}]", f"Q: {item.question}", "Gold:"]
    for g in item.gold:
        path, text = texts.get(g, ((), ""))
        lines += [f"  {g} ({' > '.join(path)})", "    " + text[:600].replace("\n", "\n    ")]
    lines.append("Pool:")
    for n, ref in enumerate(pooled, start=1):
        path, text = texts.get(ref, ((), ""))
        lines.append(f"  {n}. {ref} ({' > '.join(path)}): {text[:200]!r}")
    return "\n".join(lines)


def _parse_gold(raw: str) -> tuple[GoldRef, ...]:
    refs = []
    for part in raw.split(";"):
        source, _, anchor = part.strip().partition("#")
        refs.append(GoldRef(source, anchor))
    return tuple(refs)


def review(
    path: Path,
    chunks: list[Chunk],
    *,
    ask: Callable[[str], str],
    show: Callable[[str], None],
    pool: Callable[[str], list[Chunk]] = lambda q: [],
) -> int:
    items = read_items(path)
    texts = _section_texts(chunks)
    sections = corpus_sections(chunks)
    count = lambda status: sum(i.status == status for i in items)  # noqa: E731
    show(f"{count('draft')} to review, {count('accepted')} accepted, {count('rejected')} rejected")
    for idx in range(len(items)):
        if items[idx].status != "draft":
            continue
        item = items[idx]
        pooled = _pool(item, pool)
        show(_describe(item, texts, pooled))
        while True:
            answer = ask(PROMPT).strip()
            new: GoldenItem | None = None
            if answer == "q":
                return count("draft")
            if answer == "s":
                break
            if answer == "a":
                new = replace(item, status="accepted", label_origin="human_reviewed")
            elif answer.startswith("+") and item.category == "single-hop":
                try:
                    picks = [pooled[int(n) - 1] for n in answer[1:].split()]
                except (ValueError, IndexError):
                    show(f"pick numbers between 1 and {len(pooled)}")
                    continue
                new = replace(item, gold=item.gold + tuple(p for p in picks if p not in item.gold), status="accepted", label_origin="human_corrected")
            elif answer == "e":
                question = ask("question (blank keeps): ").strip() or item.question
                raw = ask("gold as source#anchor;... (blank keeps): ").strip()
                new = replace(item, question=question, gold=_parse_gold(raw) if raw else item.gold, status="accepted", label_origin="human_corrected")
            elif answer == "r":
                new = replace(item, status="rejected", review_note=ask("reason: ").strip(), label_origin="human_reviewed")
            else:
                show("unknown key")
                continue
            problems = validate([new], sections)
            if problems:
                show("refused: " + "; ".join(problems))
                continue
            items[idx] = new
            write_items(items, path)
            break
    return count("draft")


def _default_pool(chunks: list[Chunk]) -> tuple[Callable[[str], list[Chunk]], str]:
    from rag.bm25 import BM25Index

    bm25 = BM25Index.build(chunks)
    try:
        from rag.config import Settings
        from rag.dense import DenseIndex
        from rag.embed import Embedder

        settings = Settings.from_env()
        dense = DenseIndex.load(Path(settings.dense_dir), chunks)
        embedder = Embedder(cache_dir=settings.model_cache_dir)
    except Exception as e:  # no model or vectors: BM25 only, and say so
        return (lambda q: [h.chunk for h in bm25.search(q, 5)]), f"pool: BM25 top 5 only ({type(e).__name__})"
    return (
        lambda q: [h.chunk for h in bm25.search(q, 5)] + [h.chunk for h in dense.search(embedder.embed_query(q), 5)]
    ), "pool: BM25 plus dense top 5"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m evals.review", description="Review golden items.")
    parser.add_argument("items", type=Path)
    parser.add_argument("--chunks", type=Path, default=Path("data/chunks.jsonl"))
    args = parser.parse_args(argv)
    from rag.build_chunks import read_chunks

    chunks = read_chunks(args.chunks)
    pool, note = _default_pool(chunks)
    print(note)
    try:
        left = review(args.items, chunks, ask=input, show=print, pool=pool)
    except (KeyboardInterrupt, EOFError):
        print("\nstopped; every decision so far is saved")
        return 1
    print(f"{left} still to review")
    return 0


if __name__ == "__main__":
    sys.exit(main())
