"""Smoke check: obvious questions retrieve their tutorial page in the top 4.

Uses the committed data/chunks.jsonl. Seed of the P1 retrieval gate; do not tune
retrieval to these questions specifically.
"""

from pathlib import Path

import pytest

from rag.bm25 import BM25Index
from rag.build_chunks import read_chunks

CHUNKS = Path(__file__).resolve().parents[1] / "data" / "chunks.jsonl"

T = "docs/en/docs/tutorial/"

# Each question lists every page that genuinely answers it (relevance judged by reading the pages).
CASES = [
    ("How do I declare a path parameter?", {T + "path-params.md"}),
    (
        "How do I use query parameters?",
        {T + "query-params.md", T + "query-params-str-validations.md", T + "query-param-models.md"},
    ),
    ("How do I enable CORS?", {T + "cors.md"}),
    ("How do I run background tasks after returning a response?", {T + "background-tasks.md"}),
    (
        "How do I set the response status code?",
        {
            T + "response-status-code.md",
            T + "path-operation-configuration.md",  # has a "Response Status Code" section
            "docs/en/docs/advanced/response-change-status-code.md",
        },
    ),
]


@pytest.fixture(scope="module")
def index() -> BM25Index:
    if not CHUNKS.exists():
        pytest.skip("data/chunks.jsonl not built")
    return BM25Index.build(read_chunks(CHUNKS))


@pytest.mark.parametrize(("question", "relevant_sources"), CASES)
def test_obvious_question_retrieves_a_relevant_page_in_top_4(
    index: BM25Index, question: str, relevant_sources: set[str]
):
    sources = [h.chunk.source for h in index.search(question, k=4)]
    assert relevant_sources & set(sources), sources


@pytest.fixture(scope="module")
def hybrid():
    import time

    from rag.dense import DenseIndex
    from rag.embed import Embedder
    from rag.hybrid import HybridRetriever
    from rag.config import Settings

    bm25 = BM25Index.build(read_chunks(CHUNKS))
    dense = DenseIndex.load(CHUNKS.parent / "dense", bm25.chunks)
    retriever = HybridRetriever(bm25, dense, Embedder, min_dense_score=Settings().min_dense_score)
    retriever.start()
    deadline = time.time() + 60
    while retriever.status()["retrieval"] != "hybrid":
        assert retriever.status().get("dense") != "off", retriever.status()
        assert time.time() < deadline
        time.sleep(0.05)
    return retriever


@pytest.mark.model
@pytest.mark.parametrize(("question", "relevant_sources"), CASES)
def test_hybrid_keeps_obvious_questions_in_top_4(hybrid, question: str, relevant_sources: set[str]):
    sources = [h.chunk.source for h in hybrid.search(question, k=4)]
    assert relevant_sources & set(sources), sources


@pytest.mark.model
@pytest.mark.parametrize("question", ["asdf qwer zxcv", "the weather in Paris tomorrow"])
def test_hybrid_returns_nothing_for_nonsense(hybrid, question: str):
    assert hybrid.search(question, k=4) == []
