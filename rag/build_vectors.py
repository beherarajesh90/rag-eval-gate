"""Embed every chunk offline and save the vectors with metadata that ties them to the
chunks and the model (D15: batch embedding is too slow and memory-hungry for Render).

Usage: python -m rag.build_vectors [--chunks data/chunks.jsonl] [--out data/dense]
Row i of vectors.npy belongs to chunk i of the chunks file.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from rag.build_chunks import chunk_digest, read_chunks
from rag.embed import DIM, MODEL_NAME
from rag.types import Chunk

BATCH = 32


def write_vectors(directory: Path, vectors: np.ndarray, chunks: list[Chunk], model: str, fastembed_version: str) -> None:
    if vectors.shape != (len(chunks), DIM):
        raise ValueError(f"vectors shape {vectors.shape} does not match {len(chunks)} chunks of dimension {DIM}")
    directory.mkdir(parents=True, exist_ok=True)
    np.save(directory / "vectors.npy", vectors.astype(np.float32))
    meta = {
        "model": model,
        "fastembed": fastembed_version,
        "dim": DIM,
        "count": len(chunks),
        "chunks_digest": chunk_digest(chunks),
    }
    (directory / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8", newline="\n")


def read_meta(directory: Path) -> dict:
    return json.loads((directory / "meta.json").read_text(encoding="utf-8"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m rag.build_vectors", description=__doc__.splitlines()[0])
    parser.add_argument("--chunks", type=Path, default=Path("data/chunks.jsonl"))
    parser.add_argument("--out", type=Path, default=Path("data/dense"))
    args = parser.parse_args(argv)

    import fastembed

    from rag.bm25 import index_text
    from rag.embed import Embedder

    chunks = read_chunks(args.chunks)
    embedder = Embedder()
    started = time.perf_counter()
    rows = []
    for i in range(0, len(chunks), BATCH):
        rows.append(embedder.embed_documents([index_text(c) for c in chunks[i : i + BATCH]]))
        print(f"\r{min(i + BATCH, len(chunks))}/{len(chunks)}", end="", file=sys.stderr)
    vectors = np.concatenate(rows) if rows else np.zeros((0, DIM), dtype=np.float32)
    write_vectors(args.out, vectors, chunks, MODEL_NAME, fastembed.__version__)
    print(f"\nembedded {len(chunks)} chunks in {time.perf_counter() - started:.0f} s into {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
