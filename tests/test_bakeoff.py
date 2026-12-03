"""Bake-off runner end to end on a 6-chunk corpus with fake models (no network, no downloads)."""

import json
import zlib

import httpx
import numpy as np
import pytest

import evals.bakeoff as bk
from evals.embedders import EmbedderUnavailable, OpenAICompatDense
from evals.golden.schema import GoldenItem, GoldRef, write_items
from test_qdrant_store import CH2


def item(id, question, gold, category="single-hop", split="dev"):
    return GoldenItem(id, category, question, tuple(GoldRef(f"q{g}.md", f"x{g}") for g in gold), "doc", split, "llm_reviewed", "c", "sha", status="accepted")


ITEMS = [
    item("cors", "cors origin", [0]),
    item("path", "path braces", [1]),
    item("tasks", "background later", [2]),
    item("how", "how?", [4]),
    item("none", "zebra quantum", [], category="unanswerable"),
]


def _hash_vec(text, dim):
    v = np.zeros(dim, dtype=np.float32)
    for w in text.lower().replace("?", "").split():
        v[zlib.crc32(w.encode()) % dim] += 1.0
    v[-1] += 0.01  # never all zero
    return v / np.linalg.norm(v)


class FakeDense:
    def __init__(self, dim):
        self.dim = dim

    def embed_documents(self, texts):
        return np.stack([_hash_vec(t, self.dim) for t in texts])

    def embed_query(self, text):
        return _hash_vec(text, self.dim)


class FakeSparse:
    def _sv(self, text):
        from qdrant_client import models as m

        words = sorted({zlib.crc32(w.encode()) % 1000 for w in text.lower().split() if w.isalpha()})
        return m.SparseVector(indices=words, values=[1.0] * len(words))

    def embed_documents(self, texts):
        return [self._sv(t) for t in texts]

    def embed_query(self, text):
        return self._sv(text)


def fake_factory(candidate, threads):
    if getattr(candidate, "runtime", "") == "ollama":
        raise EmbedderUnavailable("ollama down")
    if hasattr(candidate, "dim"):
        return FakeDense(candidate.dim)
    return FakeSparse()


@pytest.fixture
def setup(tmp_path, monkeypatch):
    monkeypatch.setattr(bk, "_read_corpus", lambda settings: CH2)
    path = tmp_path / "items.jsonl"
    write_items(ITEMS, path)

    def run(*args, factory=fake_factory):
        out = tmp_path / "out.json"
        code = bk.main(["--items", str(path), "--cache", str(tmp_path / "c.sqlite"), "--out", str(out), *args], factory=factory)
        return code, (json.loads(out.read_text(encoding="utf-8")) if out.exists() else None), out

    return run


def test_dense_stage_scores_available_and_skips_unavailable(setup):
    code, res, _ = setup("--stages", "dense", "--dense", "bge-small,granite-small-r2,embeddinggemma")
    assert code == 0
    rows = res["stages"]["dense"]["rows"]
    assert rows["embeddinggemma"] == {"status": "not run", "reason": "ollama down"}
    assert rows["bge-small"]["status"] == rows["granite-small-r2"]["status"] == "ok"
    assert res["stages"]["dense"]["selection"]["winner"] in ("bge-small", "granite-small-r2")
    assert res["stages"]["dense"]["cpu_winner"] in ("bge-small", "granite-small-r2")
    row = rows["bge-small"]
    assert row["meta"]["runtime"] == "fastembed"
    assert {"p50", "p95", "runtime"} <= set(row["latency_ms"]) and row["latency_ms"]["runtime"] == "cpu-1-thread"
    assert set(row["top_cosine"]) == {"answerable", "unanswerable"} and len(row["top_cosine"]["answerable"]) == 3
    per_q = {q["id"]: q for q in row["evaluation"]["per_question"]}
    assert per_q["cors"]["recall@4"] == 1.0
    assert res["split"] == "dev" and res["chunks_digest"] and res["golden_digest"]


def test_cache_makes_the_second_run_free(setup):
    calls = []

    def counting(candidate, threads):
        e = fake_factory(candidate, threads)
        orig = e.embed_documents
        e.embed_documents = lambda texts: calls.append(len(texts)) or orig(texts)
        return e

    setup("--stages", "dense", "--dense", "bge-small", factory=counting)
    first = list(calls)
    calls.clear()
    setup("--stages", "dense", "--dense", "bge-small", factory=counting)
    assert sum(first) > 1 and calls == [1]  # only the parity re-embed of chunk 0


def test_results_hold_no_key(setup, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-SECRET")

    def handler(request):
        texts = json.loads(request.content)["input"]
        return httpx.Response(200, json={"data": [{"index": i, "embedding": _hash_vec(t, 1536).tolist()} for i, t in enumerate(texts)]})

    def factory(candidate, threads):
        if candidate.runtime == "openai":
            return OpenAICompatDense(candidate.model_id, base_url="https://api.example/v1", key_env="OPENAI_API_KEY", transport=httpx.MockTransport(handler))
        return fake_factory(candidate, threads)

    code, res, out = setup("--stages", "dense", "--dense", "bge-small,openai-3-small", factory=factory)
    assert code == 0 and res["stages"]["dense"]["rows"]["openai-3-small"]["status"] == "ok"
    assert res["stages"]["dense"]["rows"]["openai-3-small"]["latency_ms"]["runtime"] == "hosted"
    assert "SECRET" not in out.read_text(encoding="utf-8")


def test_question_without_sparse_terms_is_a_miss(setup):
    code, res, _ = setup("--stages", "sparse", "--sparse", "bm25s,qdrant-bm25")
    assert code == 0
    for name in ("bm25s", "qdrant-bm25"):
        row = res["stages"]["sparse"]["rows"][name]
        assert row["status"] == "ok"
        per_q = {q["id"]: q for q in row["evaluation"]["per_question"]}
        assert per_q["how"]["recall@4"] == 0.0 and per_q["cors"]["recall@4"] == 1.0
    assert res["stages"]["sparse"]["selection"]["winner"] in ("bm25s", "qdrant-bm25")


def test_unknown_candidate_name_exits_2(setup, capsys):
    with pytest.raises(SystemExit) as info:
        setup("--stages", "dense", "--dense", "nope")
    assert info.value.code == 2 and "nope" in capsys.readouterr().err


def test_golden_mismatch_exits_1(tmp_path, monkeypatch):
    monkeypatch.setattr(bk, "_read_corpus", lambda settings: CH2)
    path = tmp_path / "items.jsonl"
    write_items([item("bad", "q", [9])], path)
    assert bk.main(["--items", str(path), "--stages", "dense", "--dense", "bge-small", "--out", str(tmp_path / "o.json")], factory=fake_factory) == 1
