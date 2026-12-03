"""Semantic chunker, tested with a fake embedder (the real one arrives with dense retrieval)."""

import warnings

import numpy as np
import pytest

from rag.chunk import approx_tokens
from rag.chunkers import chunk_semantic
from rag.loaders.markdown import load_markdown


def _doc(text: str):
    return load_markdown(text, project="p", source="a.md", url="https://x/a")


def topic_embed(texts):
    rows = []
    for t in texts:
        if "rocket" in t:
            rows.append([0.0, 1.0])
        else:
            rows.append([1.0, 0.0])
    return np.array(rows)


CATS = " ".join(f"Cats sleep a lot on day {i}." for i in range(4))
ROCKETS = " ".join(f"A rocket launches on day {i}." for i in range(4))


def test_semantic_splits_where_topic_changes():
    doc = _doc(f"{CATS} {ROCKETS}")
    chunks = chunk_semantic(doc, embed=topic_embed, size=500)
    assert len(chunks) == 2
    assert chunks[1].text.startswith("A rocket launches on day 0.")


def test_semantic_respects_size():
    doc = _doc(" ".join(f"Cats nap in sunny spot number {i}." for i in range(250)))
    chunks = chunk_semantic(doc, embed=topic_embed, size=128)
    assert len(chunks) > 1
    assert all(approx_tokens(c.text) <= 128 for c in chunks)


def test_semantic_keeps_fenced_code_in_one_unit():
    code = "```python\n# A rocket. Launch it.\nx = 1. \ny = 2\n```"
    doc = _doc(f"{CATS}\n\n{code}\n\n{CATS}")
    chunks = chunk_semantic(doc, embed=topic_embed, size=500)
    assert any(code in c.text for c in chunks)


def test_semantic_single_sentence_and_empty():
    doc = _doc("Only one sentence here.")
    assert [c.text for c in chunk_semantic(doc, embed=topic_embed)] == ["Only one sentence here."]

    def never(texts):
        raise AssertionError("embedder called for an empty document")

    assert chunk_semantic(_doc("  \n\n "), embed=never) == []


def test_semantic_zero_vectors_do_not_crash():
    doc = _doc(f"{CATS} {ROCKETS}")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        chunks = chunk_semantic(doc, embed=lambda texts: np.zeros((len(texts), 3)))
    assert chunks


def test_semantic_chunks_are_exact_slices():
    doc = _doc(f"# T\n\n{CATS}\n\n## R\n\n{ROCKETS}\n")
    chunks = chunk_semantic(doc, embed=topic_embed, size=500)
    assert [c.start for c in chunks] == sorted(c.start for c in chunks)
    for c in chunks:
        assert c.text == doc.text[c.start : c.end]
        assert c.id.startswith("p:a.md#semantic-")


def test_semantic_rejects_wrong_row_count():
    doc = _doc(f"{CATS} {ROCKETS}")
    with pytest.raises(ValueError, match="rows"):
        chunk_semantic(doc, embed=lambda texts: topic_embed(texts)[:-1])
    with pytest.raises(ValueError, match="rows"):
        chunk_semantic(doc, embed=lambda texts: np.vstack([topic_embed(texts), [[1.0, 0.0]]]))


def test_semantic_span_invariants_on_pdf_and_html():
    from pdf_fixtures import make_pdf

    from rag.loaders.html import load_html
    from rag.loaders.pdf import load_pdf

    pdf = load_pdf(make_pdf([[CATS[:80], CATS[80:]], [ROCKETS[:80], ROCKETS[80:]]]), project="p", source="a.pdf", url="u")
    html = load_html(
        f"<main><h1>T</h1><p>{CATS}</p><ul><li>{ROCKETS}</li></ul><pre>x = 1\ny = 2</pre></main>".encode(),
        project="p",
        source="a.html",
        url="u",
    )
    for doc in (pdf, html):
        chunks = chunk_semantic(doc, embed=topic_embed, size=32)
        assert [c.start for c in chunks] == sorted({c.start for c in chunks})
        covered = set()
        for c in chunks:
            assert c.text == doc.text[c.start : c.end]
            covered.update(range(c.start, c.end))
        assert all(i in covered for i, ch in enumerate(doc.text) if not ch.isspace())



@pytest.mark.model
def test_semantic_with_real_model_splits_topics():
    from rag.embed import Embedder

    cats = " ".join(
        [
            "Cats are small domesticated carnivorous mammals.",
            "They sleep for most of the day and groom their fur often.",
            "Kittens learn to hunt by playing with their siblings.",
            "A cat purrs when it is content.",
        ]
    )
    sql = " ".join(
        [
            "A database index speeds up queries on a table column.",
            "The query planner chooses between a sequential scan and an index scan.",
            "Transactions keep concurrent writes consistent.",
            "Vacuuming reclaims space from deleted rows.",
        ]
    )
    doc = _doc(f"{cats} {sql}")
    chunks = chunk_semantic(doc, embed=Embedder().embed_documents, size=500, percentile=85)
    boundary = doc.text.index("A database index")
    assert any(c.start == boundary for c in chunks)
