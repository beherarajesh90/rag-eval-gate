from pathlib import Path

from rag.chunk import approx_tokens, chunk_document, resolve_code_includes, slugify
from rag.loaders.markdown import load_markdown

PAGE = "https://x/p.md"


def _chunks(text: str, max_tokens: int = 500):
    doc = load_markdown(text, project="fastapi", source="docs/en/docs/p.md", url=PAGE)
    return chunk_document(doc, max_tokens=max_tokens)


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
    assert [c.anchor for c in chunks] == ["notes", "fixes", "fixes_1", "fixes_2"]
    assert len({c.id for c in chunks}) == len(chunks)


def test_section_with_heading_only_yields_no_chunk():
    chunks = _chunks("# A\n# B\nbody\n")
    assert [c.anchor for c in chunks] == ["b"]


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
    assert all(approx_tokens(c.text) <= 500 for c in chunks)
    assert len({c.id for c in chunks}) == len(chunks)


def test_chunk_markdown_splits_single_block_larger_than_limit():
    code = "\n".join(f"line_{i} = {i}" for i in range(500))  # one block, ~1500 words
    chunks = _chunks(f"# Code\n```python\n{code}\n```\n")
    assert all(approx_tokens(c.text) <= 500 for c in chunks)


def test_chunk_markdown_caps_code_heavy_text_by_tokens_not_words():
    long_line = " ".join(["very_long_identifier_name_here"] * 300)  # 300 words, ~2,300 tokens
    chunks = _chunks(f"# Code\n{long_line}\n")
    assert len(chunks) >= 4
    assert all(approx_tokens(c.text) <= 500 for c in chunks)


def test_approx_tokens_is_chars_over_four_rounded_up():
    assert approx_tokens("") == 0
    assert approx_tokens("abcde") == 2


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
    # Bang includes sit inside an existing fence in the docs, so they inline raw code.
    text = "```js\n{!> ../../docs_src/x/c.js!}\n```\n```py\n{!../../docs_src/x/t.py!}\n```"
    out = resolve_code_includes(text, root)
    assert out == "```js\nconsole.log(1)\n```\n```py\nprint('hi')\n```"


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


def test_resolve_code_includes_respects_ln_line_ranges(tmp_path: Path):
    root = _repo_with_code(tmp_path)
    lines = "\n".join(f"L{i}" for i in range(1, 11))
    (root / "docs_src" / "x" / "many.py").write_text(lines + "\n", encoding="utf-8")
    out = resolve_code_includes("{* ../../docs_src/x/many.py ln[2:3,5] hl[2] *}", root)
    assert "```python\nL2\nL3\nL5\n```" in out
    assert "L1\n" not in out and "L4" not in out


def test_resolve_code_includes_inlines_repeated_include_once_per_page(tmp_path: Path):
    root = _repo_with_code(tmp_path)
    text = "{* ../../docs_src/x/t.py *}\nmid\n{* ../../docs_src/x/t.py hl[1] *}"
    out = resolve_code_includes(text, root)
    assert out.count("print('hi')") == 1
    assert "(same code as above: docs_src/x/t.py)" in out
