"""Sample corpus sections for drafting golden items.

Usage: python -m evals.golden.worksheet [--n 90] [--seed 0] [--chars 1200] > worksheet.md

Deterministic for a seed; at most two sections per page; skips internal and meta pages
and sections too short to ask about. Each page shows its split, so multi-hop items can
pair pages on the same split.
"""

from __future__ import annotations

import argparse
import random
import sys
from dataclasses import dataclass
from pathlib import Path

from evals.golden.schema import assign_split
from rag.types import Chunk

EXCLUDED = (
    "docs/en/docs/contributing.md",
    "management*",
    "docs/en/docs/help-fastapi.md",
    "docs/en/docs/external-links.md",
)
MIN_CHARS = 200


@dataclass(frozen=True)
class SampledSection:
    source: str
    anchor: str
    heading_path: tuple[str, ...]
    text: str


def _excluded(source: str) -> bool:
    name = source.rsplit("/", 1)[-1]
    if name.startswith("_"):
        return True
    return any(source == e or (e.endswith("*") and name.startswith(e[:-1])) for e in EXCLUDED)


def _sections(chunks: list[Chunk]) -> dict[str, list[SampledSection]]:
    texts: dict[tuple[str, str], tuple[tuple[str, ...], list[str]]] = {}
    for c in chunks:
        if not _excluded(c.source):
            texts.setdefault((c.source, c.anchor), (c.heading_path, []))[1].append(c.text)
    by_page: dict[str, list[SampledSection]] = {}
    for (source, anchor), (path, parts) in texts.items():
        text = "\n".join(parts)
        if len(text) >= MIN_CHARS:
            by_page.setdefault(source, []).append(SampledSection(source, anchor, path, text))
    return by_page


def sample_sections(chunks: list[Chunk], *, n: int, seed: int) -> list[SampledSection]:
    rng = random.Random(seed)
    by_page = _sections(chunks)
    pages = sorted(by_page)
    rng.shuffle(pages)
    picked: list[SampledSection] = []
    for per_page in (1, 2):  # one section from every page first, then a second
        for page in pages:
            if len(picked) >= n:
                return picked
            options = [s for s in by_page[page] if s not in picked]
            if len([s for s in picked if s.source == page]) < per_page and options:
                picked.append(rng.choice(options))
    return picked


def worksheet(chunks: list[Chunk], *, n: int, seed: int, chars: int = 1200) -> str:
    out: list[str] = []
    for i, s in enumerate(sample_sections(chunks, n=n, seed=seed), start=1):
        out += [
            f"## S{i:02d} [{assign_split(s.source)}] {s.source}#{s.anchor}",
            f"Path: {' > '.join(s.heading_path)}",
            "",
            s.text[:chars],
            "",
        ]
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m evals.golden.worksheet")
    parser.add_argument("--n", type=int, default=90)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--chars", type=int, default=1200)
    parser.add_argument("--chunks", type=Path, default=Path("data/chunks.jsonl"))
    args = parser.parse_args(argv)
    from rag.build_chunks import read_chunks

    sys.stdout.reconfigure(encoding="utf-8")
    print(worksheet(read_chunks(args.chunks), n=args.n, seed=args.seed, chars=args.chars))
    return 0


if __name__ == "__main__":
    sys.exit(main())
