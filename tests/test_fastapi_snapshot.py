"""Guard: the FastAPI chunks served by the live demo must not change by accident.

Live citation links depend on chunk ids, anchors and URLs, so any change to the
FastAPI chunk set has to be deliberate and update the digest below.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from rag.build_chunks import build_chunks, chunk_digest, read_chunks

REPO = Path(__file__).resolve().parents[1]
RAW_FASTAPI = REPO / "data" / "raw" / "fastapi"
COMMITTED = REPO / "data" / "chunks.jsonl"

P0_COUNT = 1193
P0_DIGEST = "837d7f3ac48f95e356805b89a161492c0c0f8261056eb600c4ee87c7f6f316ad"


def test_fastapi_rebuild_matches_p0_digest():
    if not (RAW_FASTAPI / "docs" / "en" / "docs").is_dir():
        pytest.skip("data/raw/fastapi not fetched (python -m rag.fetch_docs)")
    chunks = build_chunks(RAW_FASTAPI, "fastapi")
    assert len(chunks) == P0_COUNT
    assert chunk_digest(chunks) == P0_DIGEST


def test_committed_fastapi_chunks_match_p0_digest():
    chunks = [c for c in read_chunks(COMMITTED) if c.project == "fastapi"]
    assert len(chunks) == P0_COUNT
    assert chunk_digest(chunks) == P0_DIGEST
