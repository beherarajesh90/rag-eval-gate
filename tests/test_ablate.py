"""Chunking ablation on a tiny fake corpus with a fake embedder."""

import hashlib

import numpy as np

from evals.ablate import CONFIGS, run_ablation, section_targets
from evals.embed_cache import EmbeddingCache
from evals.golden.schema import GoldenItem, GoldRef
from evals.metrics.retrieval import matches
from rag.document import Document, LoadReport, Section
from rag.embed import DIM
from rag.types import Chunk


def doc(source, parts):
    text, sections, pos = "", [], 0
    for anchor, body in parts:
        block = f"## {anchor}\n\n{body}\n\n"
        sections.append(Section((anchor,), anchor, 2, pos, pos + len(block), pos + len(anchor) + 4))
        text += block
        pos += len(block)
    return Document("fastapi", source, f"https://x/{source}", source, text, tuple(sections), LoadReport("fake"))


DOCS = [
    doc("docs/en/docs/a.md", [("cors", "CORSMiddleware allows browsers to call the API from other origins. " * 3), ("tasks", "BackgroundTasks run work after the response is sent. " * 30)]),
    doc("docs/en/docs/b.md", [("paths", "Path parameters are declared in the route string with braces. " * 3)]),
]


class FakeEmbedder:
    """Hashed bag of words, normalized: enough for related texts to score above 0.64."""

    def _vec(self, text):
        v = np.zeros(DIM, dtype=np.float32)
        for w in text.lower().split():
            v[int(hashlib.md5(w.strip(".,?").encode()).hexdigest(), 16) % DIM] += 1
        n = np.linalg.norm(v)
        return v / n if n else v

    def embed_documents(self, texts):
        return np.stack([self._vec(t) for t in texts]) if texts else np.zeros((0, DIM), np.float32)

    def embed_query(self, text):
        return self._vec(text)


def item(id, question, gold):
    return GoldenItem(id, "single-hop", question, (GoldRef(*gold),), "doc", "dev", "llm_reviewed", "c", "sha", status="accepted")


ITEMS = [
    item("q1", "CORSMiddleware browsers origins", ("docs/en/docs/a.md", "cors")),
    item("q2", "BackgroundTasks after the response", ("docs/en/docs/a.md", "tasks")),
    item("q3", "Path parameters route string braces", ("docs/en/docs/b.md", "paths")),
]


def test_rows_for_every_config_and_system(tmp_path):
    result = run_ablation(DOCS, ITEMS, FakeEmbedder(), EmbeddingCache(tmp_path / "e.sqlite", "fake"))
    rows = {(r["config"], r["system"]) for r in result["rows"]}
    assert rows == {(c.name, s) for c in CONFIGS for s in ("bm25", "dense", "hybrid")}
    base = next(r for r in result["rows"] if (r["config"], r["system"]) == ("heading", "hybrid"))
    assert base["aggregate"]["all"]["all"]["recall@4"][0] == 1.0
    assert "delta" not in base
    other = next(r for r in result["rows"] if (r["config"], r["system"]) == ("fixed-256", "bm25"))
    assert set(other["delta"]) == {"recall@4", "mrr@10", "ndcg@10"} and other["chunks"] > 0


def test_straddling_chunk_is_credited_to_the_section_it_mostly_covers():
    targets = section_targets(DOCS)
    cors = targets[("docs/en/docs/a.md", "cors")]
    tasks = targets[("docs/en/docs/a.md", "tasks")]
    assert (cors.start, cors.end) == (DOCS[0].sections[0].start, DOCS[0].sections[0].end)
    straddle = Chunk("x", "fastapi", "docs/en/docs/a.md", ("cors",), "cors", "u", "t", start=cors.end - 60, end=cors.end + 20)
    assert matches([straddle], [cors], mode="any") == [0]
    assert matches([straddle], [tasks], mode="any") == [None]


def test_gold_without_a_section_names_the_item(tmp_path):
    import pytest

    bad = [item("q9", "anything", ("docs/en/docs/a.md", "nope"))]
    with pytest.raises(ValueError, match="q9: .*a.md#nope"):
        run_ablation(DOCS, bad, FakeEmbedder(), EmbeddingCache(tmp_path / "e.sqlite", "fake"))
