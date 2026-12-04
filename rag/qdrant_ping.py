"""Keep the free Qdrant Cloud cluster awake: count the served collection's points.

Qdrant Cloud suspends a free cluster after a week without use. A daily GitHub Actions job
runs `python -m rag.qdrant_ping` with QDRANT_URL and QDRANT_API_KEY from repository secrets.
Exit 0 with the point count, or 1 with a message that names the host and never the key.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

from rag.config import Settings
from rag.types import Chunk


def main(*, settings: Settings | None = None, client: Any = None, chunks: list[Chunk] | None = None) -> int:
    settings = settings or Settings.from_env()
    if not settings.qdrant_url:
        print("QDRANT_URL is not set", file=sys.stderr)
        return 1
    from rag.build_chunks import read_chunks
    from rag.qdrant_store import collection_name, describe_target, open_client

    target = describe_target(settings)
    chunks = chunks if chunks is not None else read_chunks(Path(settings.chunks_path))
    name = collection_name(chunks)
    try:
        client = client or open_client(settings)
        count = client.count(name, exact=True).count
    except Exception as e:  # the message may echo request details; print only its type
        print(f"{target}: collection {name} unreachable ({type(e).__name__})", file=sys.stderr)
        return 1
    print(f"{target}: collection {name} holds {count} points")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
