from pathlib import Path

from rag.chunk import chunk_markdown, resolve_code_includes, slugify

PAGE = "https://x/p.md"


def _chunks(text: str, max_words: int = 400):
    return chunk_markdown(text, source="docs/en/docs/p.md", project="fastapi", page_url=PAGE, max_words=max_words)


def test_slugify_matches_mkdocs_style():
    assert slugify("Path Parameters & Types") == "path-parameters-types"
    assert slugify("Use `Query` here") == "use-query-here"


def test_chunk_markdown_splits_on_headings_and_tracks_path():
    text = "# Title\nintro\n\n## First\nA body\n\n## Second\nB body\n"
    chunks = _chunks(text)
    assert [c.anchor for c in chunks] == ["title", "first", "second"]
    assert chunks[2].heading_path == ("Title", "Second")
    assert "B body" in chunks[2].text
    assert all(c.project == "fastapi" and c.source == "docs/en/docs/p.md" for c in chunks)


def test_chunk_markdown_uses_explicit_heading_id_and_strips_it():
    text = "# First Steps { #first-steps }\nbody\n\n## Check it { #check-it }\nmore\n"
    chunks = _chunks(text)
    assert [c.anchor for c in chunks] == ["first-steps", "check-it"]
    assert chunks[1].heading_path == ("First Steps", "Check it")
    assert "{ #" not in chunks[1].text


def test_chunk_ids_unique_when_page_repeats_a_heading():
    text = "# Notes\nx\n\n### Fixes\na\n\n### Fixes\nb\n\n### Fixes\nc\n"
    chunks = _chunks(text)
    assert [c.anchor for c in chunks] == ["notes", "fixes", "fixes-1", "fixes-2"]
    assert len({c.id for c in chunks}) == len(chunks)


def test_chunk_markdown_keeps_fenced_code_intact():
    text = "# Title\nintro\n\n```python\n# not a heading\nx = 1\n```\n"
    chunks = _chunks(text)
    assert len(chunks) == 1
    assert "# not a heading" in chunks[0].text


def test_chunk_markdown_splits_oversized_section():
    para = " ".join(["word"] * 150)
    body = "\n\n".join([para] * 6)  # 900 words
    chunks = _chunks(f"# Big\n{body}\n")
    assert len(chunks) >= 3
    assert all(len(c.text.split()) <= 400 for c in chunks)
    assert len({c.id for c in chunks}) == len(chunks)


def test_chunk_markdown_splits_single_block_larger_than_limit():
    code = "\n".join(f"line_{i} = {i}" for i in range(500))  # one block, ~1500 words
    chunks = _chunks(f"# Code\n```python\n{code}\n```\n")
    assert all(len(c.text.split()) <= 400 for c in chunks)


def test_chunk_markdown_sets_url_from_page_url_and_anchor():
    chunks = _chunks("# Title\na\n\n## Second\nb\n")
    assert chunks[1].url == "https://x/p.md#second"


def test_chunk_markdown_handles_emoji_and_non_ascii_text():
    chunks = _chunks("# Café ☕ { #cafe }\nFastAPI rocks 🚀 — naïve résumé\n")
    assert chunks[0].anchor == "cafe"
    assert "🚀" in chunks[0].text


def test_chunk_markdown_empty_text_returns_empty_list():
    assert _chunks("") == []
    assert _chunks("   \n\n") == []


def _repo_with_code(tmp_path: Path) -> Path:
    src = tmp_path / "docs_src" / "x"
    src.mkdir(parents=True)
    (src / "t.py").write_text("print('hi')\n", encoding="utf-8")
    (src / "c.js").write_text("console.log(1)\n", encoding="utf-8")
    return tmp_path


def test_resolve_code_includes_inlines_star_directive(tmp_path: Path):
    root = _repo_with_code(tmp_path)
    out = resolve_code_includes("before\n{* ../../docs_src/x/t.py hl[1] *}\nafter", root)
    assert "```python\nprint('hi')\n```" in out
    assert "{*" not in out


def test_resolve_code_includes_inlines_bang_directives(tmp_path: Path):
    root = _repo_with_code(tmp_path)
    out = resolve_code_includes("{!> ../../docs_src/x/c.js!}\n{!../../docs_src/x/t.py!}", root)
    assert "```javascript\nconsole.log(1)\n```" in out
    assert "```python\nprint('hi')\n```" in out


def test_resolve_code_includes_marks_missing_file(tmp_path: Path):
    root = _repo_with_code(tmp_path)
    out = resolve_code_includes("{* ../../docs_src/x/nope.py *}", root)
    assert "[missing code: ../../docs_src/x/nope.py]" in out


def test_resolve_code_includes_refuses_paths_outside_repo(tmp_path: Path):
    root = _repo_with_code(tmp_path / "repo")
    (tmp_path / "secret.py").write_text("SECRET", encoding="utf-8")
    out = resolve_code_includes("{* ../../../secret.py *}", root)
    assert "SECRET" not in out
    assert "[missing code:" in out
