from pathlib import Path

from rag.bm25 import BM25Index
from rag.build_chunks import write_chunks
from rag.build_index import main
from rag.types import Chunk


def test_build_index_runs_with_empty_env_and_writes_index_dir(tmp_path: Path, monkeypatch):
    for name in ["GROQ_API_KEY", "GENERATOR_MODEL", "INDEX_DIR", "CHUNKS_PATH"]:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "data").mkdir()
    write_chunks([Chunk("c0", "fastapi", "s.md", ("H",), "h", "u", "path parameters")], tmp_path / "data" / "chunks.jsonl")

    count = main()

    assert count == 1
    assert len(BM25Index.load(tmp_path / "index" / "bm25")) == 1
