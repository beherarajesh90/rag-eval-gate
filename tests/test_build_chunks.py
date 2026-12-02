from pathlib import Path

from rag.build_chunks import build_chunks, page_url_for, read_chunks, write_chunks
from rag.types import Chunk


def _page(root: Path, rel: str, text: str) -> None:
    p = root / "docs" / "en" / "docs" / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")


def test_page_url_for_maps_source_to_docs_site():
    assert page_url_for("docs/en/docs/tutorial/first-steps.md") == "https://fastapi.tiangolo.com/tutorial/first-steps/"
    assert page_url_for("docs/en/docs/tutorial/index.md") == "https://fastapi.tiangolo.com/tutorial/"
    assert page_url_for("docs/en/docs/index.md") == "https://fastapi.tiangolo.com/"


def test_write_then_read_chunks_roundtrip(tmp_path: Path):
    chunks = [
        Chunk("id1", "fastapi", "docs/en/docs/a.md", ("A", "B ☕"), "b", "https://x/#b", "text 🚀"),
    ]
    path = tmp_path / "chunks.jsonl"
    write_chunks(chunks, path)
    assert read_chunks(path) == chunks


def test_write_chunks_uses_lf_line_endings_and_utf8(tmp_path: Path):
    chunks = [Chunk(f"id{i}", "fastapi", "s.md", ("H",), "h", "u", "line one\nline two ☕") for i in range(2)]
    path = tmp_path / "chunks.jsonl"
    write_chunks(chunks, path)
    data = path.read_bytes()
    assert b"\r" not in data
    assert "☕".encode("utf-8") in data


def test_build_chunks_assigns_project_and_relative_posix_source(tmp_path: Path):
    _page(tmp_path, "tutorial/first-steps.md", "# First Steps { #first-steps }\nHello\n")

    chunks = build_chunks(tmp_path, "fastapi")

    assert len(chunks) == 1
    c = chunks[0]
    assert c.project == "fastapi"
    assert c.source == "docs/en/docs/tutorial/first-steps.md"
    assert c.url == "https://fastapi.tiangolo.com/tutorial/first-steps/#first-steps"
    assert all("\\" not in x for x in (c.source, c.id, c.url))


def test_build_chunks_applies_default_excludes(tmp_path: Path):
    _page(tmp_path, "a.md", "# A\nbody\n")
    _page(tmp_path, "release-notes.md", "# Release Notes\nbody\n")
    _page(tmp_path, "reference/apirouter.md", "# APIRouter\nbody\n")

    sources = {c.source for c in build_chunks(tmp_path, "fastapi")}

    assert sources == {"docs/en/docs/a.md"}
