"""Chunk and embed the restricted demo documents in `data/internal/` (all fictional).

They get their own chunks file and vectors, so the public corpus, its search statistics and
every number measured on it stay exactly as they were. Run after editing a document:

Usage: python -m rag.build_internal
"""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

from rag.build_chunks import write_chunks
from rag.build_vectors import main as build_vectors
from rag.chunkers import chunk
from rag.loaders.markdown import load_markdown
from rag.types import Chunk

ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = ROOT / "data" / "internal"
PROJECT = "internal"
BLOB = "https://github.com/beherarajesh90/rag-eval-gate/blob/master/data/internal/"


def internal_chunks(source_dir: Path = SOURCE_DIR) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in sorted(source_dir.glob("*.md")):
        doc = load_markdown(path.read_text(encoding="utf-8"), project=PROJECT, source=f"data/internal/{path.name}",
                            url=BLOB + path.name)
        # The title block holds only the "fictional" note; it would take a passage slot and say nothing.
        chunks += [replace(c, start=-1, end=-1) for c in chunk(doc, "heading", size=256) if len(c.heading_path) > 1]
    return chunks


def main() -> int:
    path = SOURCE_DIR / "chunks.jsonl"
    write_chunks(internal_chunks(), path)
    return build_vectors(["--chunks", str(path), "--out", str(SOURCE_DIR / "dense")])


if __name__ == "__main__":
    sys.exit(main())
