from pathlib import Path

from rag.bm25 import BM25Index, tokenize
from rag.types import Chunk


def _chunk(i: int, text: str, project: str = "fastapi") -> Chunk:
    return Chunk(f"c{i}", project, f"s{i}.md", (f"H{i}",), f"h{i}", f"u{i}", text)


CHUNKS = [
    _chunk(0, "Path parameters are declared in the path string."),
    _chunk(1, "Query parameters are the other function parameters."),
    _chunk(2, "Use a response model to declare the output shape."),
]


def test_tokenize_lowercases_stems_and_drops_stopwords():
    assert tokenize("The Parameters are declared") == ["paramet", "declar"]


def test_tokenize_query_also_drops_question_words():
    from rag.bm25 import tokenize_query

    assert tokenize_query("How do I declare a path parameter?") == ["declar", "path", "paramet"]
    assert tokenize("How do I declare") == ["how", "do", "declar"]  # corpus side keeps them


def test_bm25_ranks_matching_chunk_first():
    hits = BM25Index.build(CHUNKS).search("query parameters", k=3)
    assert hits[0].chunk.id == "c1"
    assert [h.rank for h in hits] == list(range(1, len(hits) + 1))


def test_bm25_stemming_matches_singular_to_plural():
    hits = BM25Index.build(CHUNKS).search("parameter", k=3)
    assert {h.chunk.id for h in hits} == {"c0", "c1"}


def test_bm25_k_larger_than_corpus_is_clamped():
    hits = BM25Index.build(CHUNKS).search("parameters", k=50)
    assert 1 <= len(hits) <= len(CHUNKS)


def test_bm25_only_returns_positive_scores():
    hits = BM25Index.build(CHUNKS).search("response model", k=3)
    assert [h.chunk.id for h in hits] == ["c2"]
    assert all(h.score > 0 for h in hits)


def test_bm25_project_filter_applies_before_truncation():
    chunks = [_chunk(i, "parameters everywhere", project="other") for i in range(5)]
    chunks.append(_chunk(9, "parameters here too"))
    hits = BM25Index.build(chunks).search("parameters", k=1, project="fastapi")
    assert [h.chunk.id for h in hits] == ["c9"]


def test_bm25_blank_stopword_or_unknown_query_returns_empty():
    index = BM25Index.build(CHUNKS)
    assert index.search("", k=3) == []
    assert index.search("   ", k=3) == []
    assert index.search("the and of", k=3) == []
    assert index.search("zzzunknownzzz", k=3) == []


def test_bm25_save_load_roundtrip_gives_same_results(tmp_path: Path):
    index = BM25Index.build(CHUNKS)
    index.save(tmp_path / "idx")
    loaded = BM25Index.load(tmp_path / "idx")
    assert len(loaded) == len(CHUNKS)
    q = "declare the path"
    assert [(h.chunk, round(h.score, 6)) for h in loaded.search(q, k=3)] == [
        (h.chunk, round(h.score, 6)) for h in index.search(q, k=3)
    ]
