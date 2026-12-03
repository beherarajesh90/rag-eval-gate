"""Load any supported file, chunk it, and print what happened at each stage.

Usage: python -m rag.ingest <file> [--strategy heading|fixed|recursive|semantic] [--size N] [--overlap N]
       [--compare [--semantic]]
The semantic strategy loads the bge-small embedding model, so it is opt-in in --compare.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from rag.chunk_stats import ChunkStats, chunk_stats
from rag.chunkers import LIVE_STRATEGIES, chunk, chunk_semantic
from rag.types import Chunk
from rag.document import Document, LoadError
from rag.loaders.registry import SUPPORTED, load_bytes


def _na(value: int | None) -> str:
    return "n/a" if value is None else str(value)


def _chunks(doc: Document, strategy: str, size: int, overlap: int) -> list[Chunk]:
    if strategy != "semantic":
        return chunk(doc, strategy, size=size, overlap=overlap)
    if overlap:
        raise ValueError("The semantic strategy has no overlap.")
    import rag.embed

    return chunk_semantic(doc, embed=rag.embed.Embedder().embed_documents, size=size)


def _report(doc: Document, strategy: str, size: int, overlap: int) -> None:
    chunks = _chunks(doc, strategy, size, overlap)
    stats = chunk_stats(doc, chunks)
    print(f"loader: {doc.report.loader}")
    print(f"title: {doc.title}")
    print(f"characters: {len(doc.text)}")
    print(f"sections: {len(doc.sections)}")
    print(f"strategy: {strategy} (size {size}, overlap {overlap})")
    print(f"chunks: {stats.count}")
    if stats.count:
        print(f"chunk tokens: min {stats.tokens_min}, median {stats.tokens_median:g}, max {stats.tokens_max}")
    print(f"coverage: {stats.coverage:.1%}")
    print(f"cross-section chunks: {stats.cross_section}")
    print(f"split code blocks: {_na(stats.split_code_blocks)}")
    print(f"split tables: {_na(stats.split_tables)}")
    print(f"dropped: {', '.join(doc.report.dropped) or 'nothing'}")
    print(f"warnings: {'; '.join(doc.report.warnings) or 'none'}")
    for section in doc.sections[:3]:
        print(f"  section: {' > '.join(section.heading_path) or '(before first heading)'}")


def _compare(doc: Document, size: int, overlap: int, semantic: bool = False) -> None:
    print(f"{doc.title} ({doc.report.loader}, {len(doc.text)} characters, {len(doc.sections)} sections)")
    print(f"size {size}, overlap {overlap} (heading and semantic never overlap)")
    header = ("strategy", "chunks", "tokens min/median/max", "coverage", "cross-section", "split code", "split tables")
    rows: list[tuple[str, ...]] = [header]
    strategies = (*LIVE_STRATEGIES, "semantic") if semantic else LIVE_STRATEGIES
    for strategy in strategies:
        no_overlap = strategy in ("heading", "semantic")
        stats: ChunkStats = chunk_stats(doc, _chunks(doc, strategy, size, 0 if no_overlap else overlap))
        rows.append(
            (
                strategy,
                str(stats.count),
                f"{stats.tokens_min}/{stats.tokens_median:g}/{stats.tokens_max}",
                f"{stats.coverage:.1%}",
                str(stats.cross_section),
                _na(stats.split_code_blocks),
                _na(stats.split_tables),
            )
        )
    widths = [max(len(r[i]) for r in rows) for i in range(len(header))]
    for r in rows:
        print("  ".join(cell.ljust(w) for cell, w in zip(r, widths)).rstrip())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m rag.ingest", description=__doc__.splitlines()[0])
    parser.add_argument("file", type=Path, help=f"a {', '.join(SUPPORTED)} file")
    parser.add_argument("--strategy", choices=(*LIVE_STRATEGIES, "semantic"), default="heading", help="chunking strategy")
    parser.add_argument("--size", type=int, default=500, help="chunk size limit (approx tokens)")
    parser.add_argument("--overlap", type=int, default=0, help="overlap for fixed and recursive (approx tokens)")
    parser.add_argument("--compare", action="store_true", help="compare every strategy that runs without a model")
    parser.add_argument("--semantic", action="store_true", help="with --compare, add the semantic strategy (loads the model)")
    args = parser.parse_args(argv)

    try:
        doc = load_bytes(args.file.read_bytes(), args.file.name, project="local", url=args.file.resolve().as_uri())
    except (LoadError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1

    try:
        if args.compare:
            _compare(doc, args.size, args.overlap, args.semantic)
        else:
            _report(doc, args.strategy, args.size, args.overlap)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
