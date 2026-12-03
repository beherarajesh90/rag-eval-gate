"""Regression tests from the P1b final review."""

import time

import pytest

from rag.chunk import chunk_document
from rag.chunk_stats import chunk_stats
from rag.chunkers import chunk
from rag.loaders.html import load_html
from rag.loaders.markdown import load_markdown


def _md(text: str):
    return load_markdown(text, project="p", source="a.md", url="https://x/a")


# C1: statistics must stay fast on capped uploads.
@pytest.mark.parametrize(
    "unit",
    ["|a\n|b\n\n", "```\n```\n", "# h\nbody text here ok\n"],
    ids=["tables", "fences", "sections"],
)
def test_stats_are_fast_on_one_megabyte(unit):
    doc = _md(unit * (1_000_000 // len(unit)))
    chunks = chunk(doc, "fixed", size=16)
    start = time.perf_counter()
    chunk_stats(doc, chunks)
    assert time.perf_counter() - start < 3.0


# I2: a part the locator cannot place must not get a whole-body span or break order.
def test_whitespace_tail_in_unclosed_fence_keeps_spans_ordered():
    doc = _md("# T\n\n```\n" + "x" * 50 + "\n" + " " * 20 + "\n")
    chunks = chunk_document(doc, max_tokens=16)
    starts = [c.start for c in chunks]
    assert starts == sorted(set(starts))
    for c in chunks:
        assert c.text.split("\n\n", 1)[-1].strip()


# I3: sizes are bounded.
def test_huge_size_is_rejected():
    with pytest.raises(ValueError):
        chunk(_md("text"), "heading", size=10**7)


# I4: coverage counts section bodies, so heading chunks are not shown as losing text.
def test_heading_coverage_is_complete():
    doc = _md("# Title\nintro\n\n## A\nbody a\n\n## B\nbody b\n")
    assert chunk_stats(doc, chunk(doc, "heading")).coverage == 1.0
    assert chunk_stats(doc, chunk(doc, "fixed", size=16)).coverage == 1.0


# Re-graded: table counts must not include code or prose with pipes.
def test_pipes_in_code_and_prose_are_not_tables():
    doc = _md("# T\n\n```bash\ncat a | grep b\nsort | uniq\n```\n\nUse cat a | grep b.\nThen sort | uniq.\n")
    assert chunk_stats(doc, chunk(doc, "fixed", size=16)).split_tables == 0


def test_html_tables_still_counted():
    cells = "".join(f"<tr><td>cell {i}</td><td>value {i}</td></tr>" for i in range(40))
    html = load_html(f"<main><h1>T</h1><table>{cells}</table></main>".encode(), project="p", source="a.html", url="u")
    assert chunk_stats(html, chunk(html, "fixed", size=32)).split_tables == 1


# Re-graded: overlap never yields a chunk contained in the previous one.
@pytest.mark.parametrize("strategy", ["fixed", "recursive"])
@pytest.mark.parametrize(
    "text",
    ["x" * 35 + " " + "x" * 32, "word " * 50 + "ab\n\n", "alpha beta  ab\n\n" * 20, "x" * 1000],
)
def test_overlap_never_repeats_a_whole_chunk(strategy, text):
    doc = _md(text)
    chunks = chunk(doc, strategy, size=16, overlap=8)
    for a, b in zip(chunks, chunks[1:]):
        assert b.end > a.end, (a.start, a.end, b.start, b.end)
