"""Build the BM25 index from the chunks file. Needs no API key.

Usage: python -m rag.build_index   (paths from CHUNKS_PATH / INDEX_DIR, defaults in Settings)
"""

from __future__ import annotations

from pathlib import Path

from rag.bm25 import BM25Index
from rag.build_chunks import read_chunks
from rag.config import Settings


def main() -> int:
    settings = Settings.from_env()
    chunks = read_chunks(Path(settings.chunks_path))
    BM25Index.build(chunks).save(Path(settings.index_dir))
    return len(chunks)


if __name__ == "__main__":
    print(f"indexed {main()} chunks")
