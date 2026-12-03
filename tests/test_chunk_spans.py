"""Chunk spans: each chunk records where its body text sits in Document.text."""

import json

from pdf_fixtures import make_pdf

from rag.build_chunks import read_chunks
from rag.chunk import chunk_document
from rag.loaders.html import load_html
from rag.loaders.markdown import load_markdown
from rag.loaders.pdf import load_pdf

LONG = "\n\n".join(f"Paragraph {i} " + "word " * 60 for i in range(12))
MD = f"# Title\nintro line\n\n## Alpha\n{LONG}\n\n## Beta\nshort body\nsecond line\n"


def _md(text):
    return load_markdown(text, project="p", source="a.md", url="https://x/a")


def _body_lines(chunk):
    lines = chunk.text.split("\n")
    if chunk.heading_path:
        lines = lines[2:]  # header line and the blank line after it
    return [line for line in lines if line.strip()]


def _check_invariants(doc, chunks):
    assert chunks
    previous = -1
    for c in chunks:
        assert 0 <= c.start < c.end <= len(doc.text)
        assert c.start > previous
        previous = c.start
        window = doc.text[c.start : c.end]
        for line in _body_lines(c):
            assert line in window, (line, window)


def test_heading_chunk_span_contains_its_body_lines():
    doc = _md(MD)
    chunks = chunk_document(doc, max_tokens=200)
    assert len(chunks) > 4
    _check_invariants(doc, chunks)
    for c in chunks:
        if c.heading_path:
            assert not doc.text[c.start : c.end].startswith("#")


def test_heading_chunk_spans_are_ordered_and_in_bounds():
    doc = _md(MD)
    _check_invariants(doc, chunk_document(doc))


def test_heading_span_of_part_that_starts_and_ends_with_a_fence():
    md = "# T\n\n```Python\nx = 1\n```\n\ntail paragraph\n"
    doc = _md(md)
    chunks = chunk_document(doc, max_tokens=8)
    fence_chunk = next(c for c in chunks if "x = 1" in c.text)
    assert doc.text[fence_chunk.start : fence_chunk.end] == "```Python\nx = 1\n```"


def test_heading_spans_cover_all_body_text():
    doc = _md(MD)
    chunks = chunk_document(doc, max_tokens=120)
    covered = set()
    for c in chunks:
        covered.update(range(c.start, c.end))
    for s in doc.sections:
        for i in range(s.body_start, s.end):
            if not doc.text[i].isspace():
                assert i in covered, (i, doc.text[i - 10 : i + 10])


def test_heading_spans_for_pdf_and_html():
    pdf = load_pdf(make_pdf([["First page text", "more"], ["Second page text"]]), project="p", source="a.pdf", url="u")
    _check_invariants(pdf, chunk_document(pdf))
    html = load_html(
        b"<main><h1>T</h1><p>one <code>x</code> two</p><h2>S</h2><ul><li>a</li><li>b</li></ul></main>",
        project="p",
        source="a.html",
        url="u",
    )
    _check_invariants(html, chunk_document(html))


def test_read_chunks_without_spans_defaults_to_minus_one(tmp_path):
    line = {"id": "i", "project": "p", "source": "s", "heading_path": ["H"], "anchor": "h", "url": "u", "text": "t"}
    path = tmp_path / "c.jsonl"
    path.write_text(json.dumps(line) + "\n", encoding="utf-8")
    (chunk,) = read_chunks(path)
    assert chunk.start == chunk.end == -1
