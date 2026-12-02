from pathlib import Path

from rag.fetch_docs import select_markdown_files


def _touch(root: Path, rel: str) -> None:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("# x\n", encoding="utf-8")


def test_select_markdown_files_returns_sorted_english_markdown_only(tmp_path: Path):
    for rel in [
        "docs/en/docs/tutorial/b.md",
        "docs/en/docs/a.md",
        "docs/de/docs/c.md",
        "docs/en/docs/img.png",
    ]:
        _touch(tmp_path, rel)

    files = select_markdown_files(tmp_path)

    rels = [f.relative_to(tmp_path).as_posix() for f in files]
    assert rels == ["docs/en/docs/a.md", "docs/en/docs/tutorial/b.md"]


def test_select_markdown_files_excludes_given_names(tmp_path: Path):
    _touch(tmp_path, "docs/en/docs/a.md")
    _touch(tmp_path, "docs/en/docs/release-notes.md")

    files = select_markdown_files(tmp_path, exclude=("release-notes.md",))

    assert [f.name for f in files] == ["a.md"]


def test_select_markdown_files_excludes_folder_prefixes(tmp_path: Path):
    _touch(tmp_path, "docs/en/docs/a.md")
    _touch(tmp_path, "docs/en/docs/reference/apirouter.md")
    _touch(tmp_path, "docs/en/docs/tutorial/reference-like.md")

    files = select_markdown_files(tmp_path, exclude=("reference/",))

    rels = [f.relative_to(tmp_path).as_posix() for f in files]
    assert rels == ["docs/en/docs/a.md", "docs/en/docs/tutorial/reference-like.md"]


def test_default_excludes_cover_release_notes_and_reference():
    from rag.fetch_docs import DEFAULT_EXCLUDES

    assert "release-notes.md" in DEFAULT_EXCLUDES
    assert "reference/" in DEFAULT_EXCLUDES
