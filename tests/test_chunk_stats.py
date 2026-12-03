"""Chunk statistics: what a chunking strategy did to a document."""

import pytest
from pdf_fixtures import make_pdf

from rag.chunk_stats import chunk_stats
from rag.chunkers import chunk
from rag.loaders.html import load_html
from rag.loaders.markdown import load_markdown
from rag.loaders.pdf import load_pdf
from rag.types import Chunk

PARA = " ".join(f"Sentence {i} about dependencies and security." for i in range(8))
MD = f"# Title\nintro text\n\n## A\n{PARA}\n\n## B\n{PARA}\n\n## C\n{PARA}\n"


def _md(text: str = MD):
    return load_markdown(text, project="p", source="a.md", url="https://x/a")


def _nonspace(text: str) -> int:
    return sum(not ch.isspace() for ch in text)


def test_stats_for_heading_chunks_have_no_cross_section():
    doc = _md()
    stats = chunk_stats(doc, chunk(doc, "heading", size=500))
    assert stats.cross_section == 0
    body = sum(_nonspace(doc.text[s.body_start : s.end]) for s in doc.sections)
    assert stats.coverage == pytest.approx(body / _nonspace(doc.text))
    assert stats.count == 4


def test_fixed_chunks_cross_sections():
    doc = _md()
    stats = chunk_stats(doc, chunk(doc, "fixed", size=128))
    assert stats.cross_section >= 1
    assert stats.coverage == 1.0


def test_split_code_block_counted_once():
    code = "```python\n" + "\n".join(f"value_{i} = compute({i}, option=True)" for i in range(30)) + "\n```"
    doc = _md(f"# T\n\nbefore\n\n{code}\n\nafter\n")
    assert chunk_stats(doc, chunk(doc, "fixed", size=64)).split_code_blocks == 1
    assert chunk_stats(doc, chunk(doc, "heading", size=500)).split_code_blocks == 0


def test_split_tables_markdown_and_html():
    rows = "\n".join(f"| cell {i} | value {i} |" for i in range(40))
    md = _md(f"# T\n\n| a | b |\n|---|---|\n{rows}\n\nafter\n")
    assert chunk_stats(md, chunk(md, "fixed", size=32)).split_tables == 1
    assert chunk_stats(md, chunk(md, "heading", size=500)).split_tables == 0
    cells = "".join(f"<tr><td>cell {i}</td><td>value {i}</td></tr>" for i in range(40))
    html = load_html(f"<main><h1>T</h1><table>{cells}</table></main>".encode(), project="p", source="a.html", url="u")
    assert chunk_stats(html, chunk(html, "fixed", size=32)).split_tables == 1
    assert chunk_stats(html, chunk(html, "heading", size=500)).split_tables == 0
    pdf = load_pdf(make_pdf([["page one text"]]), project="p", source="a.pdf", url="u")
    assert chunk_stats(pdf, chunk(pdf, "fixed", size=32)).split_tables is None


def test_split_code_blocks_is_none_for_html_and_pdf():
    html = load_html(b"<main><h1>T</h1><pre>x = 1\ny = 2</pre></main>", project="p", source="a.html", url="u")
    assert chunk_stats(html, chunk(html, "fixed", size=32)).split_code_blocks is None
    pdf = load_pdf(make_pdf([["page one text"]]), project="p", source="a.pdf", url="u")
    assert chunk_stats(pdf, chunk(pdf, "fixed", size=32)).split_code_blocks is None


def test_overlap_ratio():
    doc = _md()
    assert chunk_stats(doc, chunk(doc, "fixed", size=32)).overlap_ratio == 1.0
    assert chunk_stats(doc, chunk(doc, "fixed", size=32, overlap=8)).overlap_ratio > 1.0


def test_size_stats():
    doc = _md()
    chunks = chunk(doc, "recursive", size=32)
    stats = chunk_stats(doc, chunks)
    assert stats.count == len(chunks)
    assert stats.tokens_min <= stats.tokens_median <= stats.tokens_max <= 32


def test_empty_document_stats():
    doc = _md("   \n\n ")
    stats = chunk_stats(doc, [])
    assert (stats.count, stats.tokens_min, stats.tokens_median, stats.tokens_max) == (0, 0, 0, 0)
    assert stats.coverage == 0.0
    assert stats.cross_section == 0


def test_stats_reject_chunks_without_spans():
    doc = _md()
    with pytest.raises(ValueError):
        chunk_stats(doc, [Chunk("i", "p", "a.md", (), "", "u", "text")])
