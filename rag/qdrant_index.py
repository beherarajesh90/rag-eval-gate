"""Load the committed chunks and dense vectors into Qdrant, plus Qdrant/bm25 sparse vectors.

Usage: python -m rag.qdrant_index [--recreate]
Target from the environment: QDRANT_URL (+ QDRANT_API_KEY) for Qdrant Cloud or a server,
else the local folder QDRANT_PATH (default .qdrant/). Dense vectors are never re-embedded:
they come from data/dense, checked against the chunks.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np


def main(argv: list[str] | None = None, *, client: Any = None, sparse_embedder: Any = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m rag.qdrant_index", description="Build the Qdrant collection.")
    parser.add_argument("--recreate", action="store_true", help="replace the collection if it exists")
    args = parser.parse_args(argv)

    from rag.bm25 import index_text
    from rag.build_chunks import read_chunks
    from rag.config import Settings
    from rag.dense import DenseIndex
    from rag.qdrant_store import QdrantIndex, collection_name, describe_target, open_client

    settings = Settings.from_env()
    chunks = read_chunks(Path(settings.chunks_path))
    dense = DenseIndex.load(Path(settings.dense_dir), chunks)
    vectors = np.stack([dense.vector(i) for i in range(len(dense))])
    target = describe_target(settings)
    owned = client is None
    try:
        client = client or open_client(settings)
    except RuntimeError as e:  # e.g. the local folder is locked by another process
        print(f"cannot open {target}: {e}", file=sys.stderr)
        return 1
    try:
        name = collection_name(chunks)
        if client.collection_exists(name) and not args.recreate:
            print(f"{name} already exists in {target}; pass --recreate to rebuild it")
            return 0
        began = time.time()
        if sparse_embedder is None:
            from rag.sparse import SparseEmbedder

            sparse_embedder = SparseEmbedder(cache_dir=settings.model_cache_dir, threads=None)
        sparse = sparse_embedder.embed_documents([index_text(c) for c in chunks])
        QdrantIndex.build(client, chunks, vectors, sparse=sparse, recreate=args.recreate)
        QdrantIndex.open(client, chunks, vectors)  # count and parity check of what was written
        print(f"{name}: {len(chunks)} points in {target} ({time.time() - began:.0f} s)")
        return 0
    finally:
        if owned:
            client.close()


if __name__ == "__main__":
    sys.exit(main())
