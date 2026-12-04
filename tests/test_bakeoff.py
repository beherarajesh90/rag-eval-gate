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


from rag.bm25 import BM25Index, index_text  # noqa: E402
from rag.fusion import rrf  # noqa: E402


class FakeColbert:
    def _m(self, text):
        rows = [_hash_vec(w, 96) for w in text.lower().replace("?", "").split()] or [_hash_vec("x", 96)]
        return np.stack(rows)

    def embed_documents(self, texts):
        return [self._m(t) for t in texts]

    def embed_query(self, text):
        return self._m(text)


ORDER = {index_text(c): i for i, c in enumerate(CH2)}


class FakeCross:
    def score(self, query, texts):
        return [float(ORDER[t]) for t in texts]  # higher chunk number ranks first


def full_factory(candidate, threads):
    kind = getattr(candidate, "kind", None)
    if kind == "colbert":
        return FakeColbert()
    if kind == "cross-encoder":
        return FakeCross()
    return fake_factory(candidate, threads)


def _ranked(row):
    return {q["id"]: q["ranked"] for q in row["evaluation"]["per_question"]}


def test_fusion_rows_and_winner(setup):
    code, res, _ = setup("--stages", "fusion", "--dense", "bge-small", "--sparse", "qdrant-bm25", factory=full_factory)
    assert code == 0
    st = res["stages"]["fusion"]
    assert set(st["rows"]) == {"dense-only", "fused", "served"}
    assert st["selection"]["winner"] in ("dense-only", "fused")
    assert "served" not in st["selection"]["survivors"]
    assert st["pipeline"] == {"dense": "bge-small", "sparse": "qdrant-bm25"}


def test_fusion_with_bm25s_uses_the_bm25_index(setup):
    from evals.bakeoff_store import BakeoffStore

    code, res, _ = setup("--stages", "fusion", "--dense", "bge-small", "--sparse", "bm25s", factory=full_factory)
    st = res["stages"]["fusion"]
    assert set(st["rows"]) == {"dense-only", "fused"} and "engine_check" not in st
    dense = FakeDense(384)
    store = BakeoffStore.build(CH2, dense={"d": dense.embed_documents([index_text(c) for c in CH2])})
    bm25 = BM25Index.build(CH2)
    got = _ranked(st["rows"]["fused"])
    for it in ITEMS:
        if it.category == "unanswerable":
            continue
        want = rrf([bm25.search(it.question, 20), store.dense("d", dense.embed_query(it.question), 20)], 10, 60)
        assert got[it.id] == [h.chunk.id for h in want]


def test_engine_check_with_a_native_sparse(setup):
    code, res, _ = setup("--stages", "fusion", "--dense", "bge-small", "--sparse", "qdrant-bm25", factory=full_factory)
    check = res["stages"]["fusion"]["engine_check"]
    assert check["questions"] == len(ITEMS) and check["differ"] == 0


def test_rerank_reorders_within_candidates(setup):
    code, res, _ = setup("--stages", "fusion,rerank", "--dense", "bge-small", "--sparse", "bm25s", factory=full_factory)
    assert code == 0
    st = res["stages"]["rerank"]
    assert set(st["rows"]) == {"none", "colbert", "cross-encoder"}
    base, cross, col = _ranked(st["rows"]["none"]), _ranked(st["rows"]["cross-encoder"]), _ranked(st["rows"]["colbert"])
    order = {c.id: i for i, c in enumerate(CH2)}
    for qid, ids in base.items():
        assert cross[qid] == sorted(ids, key=lambda c: -order[c])
        assert sorted(col[qid]) == sorted(ids)
    assert {"p50", "p95"} <= set(st["rows"]["cross-encoder"]["latency_ms"])
    assert st["selection"]["winner"] in ("none", "colbert", "cross-encoder")


def test_confirm_scores_only_the_chosen_pipeline(setup, tmp_path, monkeypatch):
    # a page carries gold on one split only: test items use pages 3 and 5
    test_items = [item("t-cors", "cors middleware", [3], split="test"), item("t-path", "path parameters", [5], split="test"), item("t-none", "zebra quantum", [], category="unanswerable", split="test")]
    path = tmp_path / "items.jsonl"
    write_items(ITEMS + test_items, path)
    dev = tmp_path / "dev.json"
    dev.write_text(json.dumps({"split": "dev", "stages": {
        "dense": {"selection": {"winner": "bge-small"}}, "sparse": {"selection": {"winner": "bm25s"}},
        "fusion": {"selection": {"winner": "fused"}}, "rerank": {"selection": {"winner": "cross-encoder"}}}}), encoding="utf-8")
    out = tmp_path / "test.json"
    code = bk.main(["--items", str(path), "--cache", str(tmp_path / "c.sqlite"), "--split", "test", "--confirm", str(dev), "--out", str(out)], factory=full_factory)
    assert code == 0
    res = json.loads(out.read_text(encoding="utf-8"))
    st = res["stages"]["confirm"]
    assert set(st["rows"]) == {"chosen", "served"}
    assert st["pipeline"] == {"dense": "bge-small", "sparse": "bm25s", "fusion": "fused", "rerank": "cross-encoder"}
    assert {q["split"] for q in st["rows"]["chosen"]["evaluation"]["per_question"]} == {"test"}
    assert len(st["vs_served"]["recall@4"]) == 3


def test_confirm_refuses_dev(setup, tmp_path):
    with pytest.raises(SystemExit) as info:
        setup("--confirm", str(tmp_path / "dev.json"))
    assert info.value.code == 2


def test_corpus_embedding_uses_at_most_four_threads(setup):
    seen = []

    def recording(candidate, threads):
        seen.append(threads)
        return fake_factory(candidate, threads)

    setup("--stages", "dense", "--dense", "bge-small", factory=recording)
    assert seen and None not in seen and max(seen) <= 4


def test_rerank_latency_is_one_short_pass(setup, monkeypatch):
    monkeypatch.setattr(bk, "RERANK_LATENCY_QUESTIONS", 2)
    code, res, _ = setup("--stages", "fusion,rerank", "--dense", "bge-small", "--sparse", "bm25s", factory=full_factory)
    rows = res["stages"]["rerank"]["rows"]
    assert rows["cross-encoder"]["latency_ms"]["n"] == 2 and rows["cross-encoder"]["rerank_ms"]["n"] == 2


def test_test_split_runs_only_as_confirmation(setup):
    with pytest.raises(SystemExit) as info:
        setup("--split", "test", "--stages", "dense", "--dense", "bge-small")
    assert info.value.code == 2


def test_stale_cached_query_rows_are_refused(setup):
    """Re-chunking can make the doc parity text a cache miss, so a changed model is only
    caught if a cached query row is re-checked too."""
    setup("--stages", "dense", "--dense", "bge-small")

    class Changed(FakeDense):
        def embed_query(self, text):
            return _hash_vec(text + " changed weights", self.dim)

    def factory(candidate, threads):
        return Changed(candidate.dim)

    code, res, _ = setup("--stages", "dense", "--dense", "bge-small", factory=factory)
    row = res["stages"]["dense"]["rows"]["bge-small"]
    assert row["status"] == "not run" and "parity" in row["reason"]
