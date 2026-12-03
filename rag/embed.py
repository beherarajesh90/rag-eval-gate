"""Text embeddings with fastembed's ONNX build of BAAI/bge-small-en-v1.5 (D15).

One thread, normalized float32 vectors. Queries get BGE's retrieval instruction (the
model card's advice for short queries; fastembed adds none for this model); passages
are embedded as they are.

Usage: python -m rag.embed --download [--cache-dir DIR]   (fetches the model; used by the Dockerfile)
"""

from __future__ import annotations

import argparse
import sys
from typing import Any

import numpy as np

MODEL_NAME = "BAAI/bge-small-en-v1.5"
DIM = 384
QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "


def _normalize(rows: np.ndarray) -> np.ndarray:
    rows = np.asarray(rows, dtype=np.float32).reshape(-1, DIM)
    norms = np.linalg.norm(rows, axis=1, keepdims=True)
    return np.divide(rows, norms, out=np.zeros_like(rows), where=norms > 0)


class Embedder:
    def __init__(self, model: Any | None = None, *, cache_dir: str | None = None, threads: int | None = 1) -> None:
        """`threads=None` lets ONNX use every core (offline runs); serving keeps one (D15)."""
        if model is None:
            import fastembed

            model = fastembed.TextEmbedding(MODEL_NAME, cache_dir=cache_dir, threads=threads)
        self._model = model

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, DIM), dtype=np.float32)
        return _normalize(np.array(list(self._model.passage_embed(list(texts)))))

    def embed_query(self, text: str) -> np.ndarray:
        (vector,) = list(self._model.query_embed([QUERY_INSTRUCTION + text]))
        return _normalize(np.asarray(vector))[0]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m rag.embed", description="Download the embedding model.")
    parser.add_argument("--download", action="store_true", required=True)
    parser.add_argument("--cache-dir", default=None)
    args = parser.parse_args(argv)
    embedder = Embedder(cache_dir=args.cache_dir)
    dim = embedder.embed_documents(["warm-up"]).shape[1]
    print(f"{MODEL_NAME} ready in {args.cache_dir or 'the default fastembed cache'} (dim {dim})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
