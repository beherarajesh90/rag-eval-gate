"""Span-based chunking strategies: fixed, recursive (semantic in its own file)."""

import time

import pytest

from rag.chunk import approx_tokens
from rag.chunkers import LIVE_STRATEGIES, chunk
from rag.loaders.markdown import load_markdown

PROSE = " ".join(f"Sentence number {i} talks about request bodies and path parameters." for i in range(40))
MD = f"# Title\nintro text here\n\n## A\n{PROSE}\n\n## B\nsecond section body with words\n\n{PROSE}\n"


def _doc(text: str = MD):
    return load_markdown(text, project="p", source="a.md", url="https://x/a")


def _assert_covers(doc, chunks):
    covered = set()
    for c in chunks:
        covered.update(range(c.start, c.end))
    missing = [i for i, ch in enumerate(doc.text) if not ch.isspace() and i not in covered]
    assert not missing, doc.text[missing[0] - 20 : missing[0] + 20]


def test_fixed_chunks_are_exact_slices_within_size():
    doc = _doc()
    chunks = chunk(doc, "fixed", size=32, overlap=8)
    assert len(chunks) > 5
    for c in chunks:
        assert c.text == doc.text[c.start : c.end]
        assert len(c.text) <= 128


def test_fixed_overlap_repeats_text():
    doc = _doc()
    with_overlap = chunk(doc, "fixed", size=32, overlap=8)
    assert all(b.start < a.end for a, b in zip(with_overlap, with_overlap[1:]))
    without = chunk(doc, "fixed", size=32, overlap=0)
    assert all(b.start >= a.end for a, b in zip(without, without[1:]))


def test_fixed_breaks_at_whitespace():
    doc = _doc()
    for c in chunk(doc, "fixed", size=32, overlap=8):
        assert c.start == 0 or doc.text[c.start - 1].isspace()
        assert c.end == len(doc.text) or doc.text[c.end].isspace()


def test_fixed_hard_cuts_text_without_spaces():
    doc = _doc("x" * 100_000)
    chunks = chunk(doc, "fixed", size=64, overlap=16)
    assert all(len(c.text) <= 256 for c in chunks)
    _assert_covers(doc, chunks)


def test_fixed_chunk_metadata_from_containing_section():
    doc = _doc()
    b_start = doc.text.index("## B")
    c = next(c for c in chunk(doc, "fixed", size=32) if c.start > b_start)
    assert c.heading_path[-1] == "B"
    assert c.url.endswith("#b")
    assert c.id.startswith("p:a.md#fixed-")


def test_fixed_chunk_ids_are_unique():
    chunks = chunk(_doc(), "fixed", size=32, overlap=8)
    assert len({c.id for c in chunks}) == len(chunks)


@pytest.mark.parametrize("strategy", LIVE_STRATEGIES)
def test_empty_document_yields_no_chunks(strategy):
    assert chunk(_doc("  \n\n  \n"), strategy, size=64) == []


@pytest.mark.parametrize(
    "kwargs",
    [
        {"strategy": "fixed", "size": 8},
        {"strategy": "fixed", "size": 64, "overlap": -1},
        {"strategy": "fixed", "size": 64, "overlap": 40},
        {"strategy": "heading", "size": 64, "overlap": 10},
        {"strategy": "nope", "size": 64},
    ],
)
def test_invalid_parameters_raise(kwargs):
    with pytest.raises(ValueError):
        chunk(_doc(), **kwargs)


def test_fixed_is_fast_on_one_megabyte():
    doc = _doc(PROSE * (1_000_000 // len(PROSE)))
    start = time.perf_counter()
    chunks = chunk(doc, "fixed", size=128, overlap=16)
    assert time.perf_counter() - start < 2.0
    assert all(approx_tokens(c.text) <= 128 for c in chunks)


def test_fixed_covers_all_text():
    doc = _doc()
    _assert_covers(doc, chunk(doc, "fixed", size=32, overlap=0))


def test_heading_strategy_matches_chunk_document():
    from rag.chunk import chunk_document

    doc = _doc()
    assert chunk(doc, "heading", size=100) == chunk_document(doc, max_tokens=100)


# --- recursive ---------------------------------------------------------------

def _paragraph(i: int, words: int) -> str:
    return f"P{i} " + " ".join(f"w{i}x{j}" for j in range(words))


def test_recursive_prefers_paragraph_boundaries():
    paragraphs = [_paragraph(i, 40) for i in range(3)]  # about 60 tokens each
    doc = _doc("\n\n".join(paragraphs))
    chunks = chunk(doc, "recursive", size=100)
    for p in paragraphs:
        assert any(p in c.text for c in chunks), p[:20]


def test_recursive_falls_back_to_sentences_then_words():
    sentences = " ".join(f"This is sentence {i} about routing and validation." for i in range(30))
    doc = _doc(sentences)
    for c in chunk(doc, "recursive", size=64)[:-1]:
        assert c.text.endswith(".")
    words = " ".join(f"word{j}" for j in range(300))
    doc = _doc(words)
    for c in chunk(doc, "recursive", size=64):
        assert c.start == 0 or doc.text[c.start - 1] == " "
        assert c.end == len(doc.text) or doc.text[c.end] == " "


def test_recursive_chunks_are_exact_slices_within_size():
    doc = _doc()
    chunks = chunk(doc, "recursive", size=48)
    assert len(chunks) > 3
    for c in chunks:
        assert c.text == doc.text[c.start : c.end]
        assert approx_tokens(c.text) <= 48
    _assert_covers(doc, chunks)


def test_recursive_overlap_carries_trailing_pieces():
    doc = _doc(" ".join(f"Short sentence {i} here." for i in range(200)))
    chunks = chunk(doc, "recursive", size=64, overlap=16)
    for a, b in zip(chunks, chunks[1:]):
        assert b.start < a.end
        assert a.end - b.start <= 64
    _assert_covers(doc, chunks)


def test_recursive_hard_cuts_text_without_separators():
    doc = _doc("x" * 100_000)
    chunks = chunk(doc, "recursive", size=64)
    assert all(len(c.text) <= 256 for c in chunks)
    _assert_covers(doc, chunks)


def test_recursive_is_fast_on_one_megabyte():
    doc = _doc(PROSE * (1_000_000 // len(PROSE)))
    start = time.perf_counter()
    chunks = chunk(doc, "recursive", size=128, overlap=16)
    assert time.perf_counter() - start < 2.0
    assert all(approx_tokens(c.text) <= 128 for c in chunks)
