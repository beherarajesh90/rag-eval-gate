"""Retrieval runner: per-question metrics, exclusions, output shape."""

import json
from dataclasses import replace

import pytest

from evals.golden.schema import GoldenItem, GoldRef
from evals.metrics.retrieval import GoldTarget
from evals.run_retrieval import evaluate, main, served_systems
from rag.types import Chunk, Hit

A, B, C = (Chunk(f"c{n}", "fastapi", f"{n}.md", ("H",), "x", "u", "t") for n in "abc")


def item(id, category, gold, question=None, status="accepted"):
    return GoldenItem(id, category, question or id, tuple(GoldRef(f"{g}.md", "x") for g in gold), "doc", "dev", "llm_reviewed", "c", "sha", status=status)


ITEMS = [
    item("hit", "single-hop", "a"),
    item("miss", "single-hop", "c"),
    item("half", "multi-hop", "ab"),
    item("none", "unanswerable", ""),
    item("draft", "single-hop", "a", status="draft"),
]
RANKED = {"hit": [A, B], "miss": [A, B], "half": [C, A], "none": [B], "draft": [A]}


class Fake:
    def search(self, query, k, project=None):
        return [Hit(c, 1.0 - n / 10, n + 1) for n, c in enumerate(RANKED[query][:k])]


def target(ref):
    return GoldTarget(ref.source, ref.anchor)


def by_id(result):
    return {q["id"]: q for q in result["per_question"]}


def test_per_question_values():
    q = by_id(evaluate(Fake(), ITEMS, target, k_values=(1, 4)))
    assert (q["hit"]["recall@1"], q["hit"]["mrr@4"]) == (1.0, 1.0)
    assert (q["miss"]["recall@4"], q["miss"]["ndcg@4"]) == (0.0, 0.0)
    assert (q["half"]["recall@4"], q["half"]["all_gold@4"], q["half"]["mrr@4"]) == (1.0, 0.0, 0.5)
    assert q["hit"]["ranked"] == ["ca", "cb"]


def test_unanswerable_and_drafts_excluded():
    result = evaluate(Fake(), ITEMS, target, k_values=(4,))
    q = by_id(result)
    assert "draft" not in q
    assert "recall@4" not in q["none"] and q["none"]["top_score"] == 1.0
    assert result["aggregate"]["dev"]["all"]["recall@4"][0] == pytest.approx(2 / 3)
    assert result["aggregate"]["dev"]["multi-hop"]["all_gold@4"][0] == 0.0
    assert "draft" in by_id(evaluate(Fake(), ITEMS, target, k_values=(4,), include_drafts=True))


def test_main_writes_json(tmp_path, monkeypatch):
    import evals.run_retrieval as rr
    from evals.golden.schema import write_items

    items_path = tmp_path / "items.jsonl"
    write_items(ITEMS, items_path)
    monkeypatch.setattr(rr, "served_systems", lambda settings, names: {"fake": Fake()})
    monkeypatch.setattr(rr, "_read_corpus", lambda settings: [A, B, C])
    out = tmp_path / "r.json"
    assert main(["--items", str(items_path), "--systems", "fake", "--split", "dev", "--out", str(out)]) == 0
    data = json.loads(out.read_text(encoding="utf-8"))
    assert set(data) >= {"systems", "golden_digest", "chunks_digest", "settings"}
    assert data["settings"]["embed_model"] == "BAAI/bge-small-en-v1.5"
    assert "fake" in data["systems"] and data["systems"]["fake"]["per_question"]


@pytest.mark.model
def test_served_hybrid_finds_smoke_pages():
    from pathlib import Path

    from evals.run_retrieval import served_systems
    from rag.config import Settings
    from test_retrieval_smoke import CASES

    items = [
        GoldenItem(f"s{n}", "single-hop", q, tuple(GoldRef(s, a) for s, a in _anchors(pages)), "doc", "dev", "llm_reviewed", "c", "sha", status="accepted")
        for n, (q, pages) in enumerate(CASES)
    ]
    hybrid = served_systems(Settings(), ["hybrid"])["hybrid"]
    result = evaluate(hybrid, items, target, k_values=(4,))
    assert result["aggregate"]["dev"]["all"]["recall@4"][0] == 1.0


def _anchors(pages):
    from pathlib import Path

    from rag.build_chunks import read_chunks

    chunks = read_chunks(Path(__file__).resolve().parents[1] / "data" / "chunks.jsonl")
    return sorted({(c.source, c.anchor) for c in chunks if c.source in pages})


def _write(tmp_path, items):
    from evals.golden.schema import write_items

    path = tmp_path / "items.jsonl"
    write_items(items, path)
    return path


def test_main_refuses_gold_missing_from_corpus(tmp_path, monkeypatch, capsys):
    import evals.run_retrieval as rr

    monkeypatch.setattr(rr, "_read_corpus", lambda settings: [A, B])  # no c.md
    monkeypatch.setattr(rr, "served_systems", lambda settings, names: {"fake": Fake()})
    path = _write(tmp_path, [item("miss", "single-hop", "c")])
    assert main(["--items", str(path), "--systems", "fake", "--out", str(tmp_path / "r.json")]) == 1
    assert "miss: unknown gold c.md#x" in capsys.readouterr().err
    assert not (tmp_path / "r.json").exists()


def test_main_reads_settings_from_env(tmp_path, monkeypatch):
    import evals.run_retrieval as rr

    seen = {}
    monkeypatch.setenv("MIN_DENSE_SCORE", "0.5")
    monkeypatch.setattr(rr, "_read_corpus", lambda settings: [A, B, C])
    monkeypatch.setattr(rr, "served_systems", lambda settings, names: seen.setdefault("s", settings) and {"fake": Fake()})
    path = _write(tmp_path, [item("hit", "single-hop", "a")])
    assert main(["--items", str(path), "--systems", "fake", "--out", str(tmp_path / "r.json")]) == 0
    assert seen["s"].min_dense_score == 0.5


def test_qdrant_systems_name_the_build_command_when_missing():
    from rag.config import Settings

    with pytest.raises(RuntimeError, match="python -m rag.qdrant_index"):
        served_systems(Settings(qdrant_path=":memory:"), ["qdrant-dense"])


def test_results_record_the_qdrant_target(tmp_path, monkeypatch):
    import os
    from unittest import mock

    import evals.run_retrieval as rr

    monkeypatch.setattr(rr, "_read_corpus", lambda settings: [A, B, C])
    monkeypatch.setattr(rr, "served_systems", lambda settings, names: {"qdrant-dense": Fake()})
    env = tmp_path / "x.env"
    env.write_text("QDRANT_PATH=somewhere\n", encoding="utf-8")
    monkeypatch.delenv("QDRANT_PATH", raising=False)
    monkeypatch.delenv("QDRANT_URL", raising=False)
    path = _write(tmp_path, [item("hit", "single-hop", "a")])
    out = tmp_path / "r.json"
    with mock.patch.dict(os.environ):  # load_dotenv sets variables monkeypatch never saw
        assert main(["--items", str(path), "--systems", "qdrant-dense", "--out", str(out), "--env-file", str(env)]) == 0
    assert json.loads(out.read_text(encoding="utf-8"))["settings"]["qdrant_target"] == "local somewhere"


def test_served_is_a_known_system():
    from evals.run_retrieval import SYSTEMS

    assert "served" in SYSTEMS


@pytest.mark.model
def test_served_is_dense_alone_with_the_bm25_fallback():
    """CI gates `served`: the backend's own factory (dense alone, BM25 below the threshold),
    over the numpy vectors because CI has no Qdrant secrets (cloud and numpy rank identically)."""
    from evals.run_retrieval import served_systems
    from rag.config import Settings

    s = served_systems(Settings(), ["dense", "served"])
    assert s["served"].status() == {"retrieval": "dense"}
    for q in ("how do I enable CORS for my frontend", "run work after returning a response"):
        assert [h.chunk.id for h in s["served"].search(q, 4)] == [h.chunk.id for h in s["dense"].search(q, 4)]
    assert s["served"].search("Path parameters", 1)
