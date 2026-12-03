"""Retrieval runner: per-question metrics, exclusions, output shape."""

import json
from dataclasses import replace

import pytest

from evals.golden.schema import GoldenItem, GoldRef
from evals.metrics.retrieval import GoldTarget
from evals.run_retrieval import evaluate, main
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
    monkeypatch.setattr(rr, "_chunks_digest", lambda settings: "d")
    out = tmp_path / "r.json"
    assert main(["--items", str(items_path), "--systems", "fake", "--split", "dev", "--out", str(out)]) == 0
    data = json.loads(out.read_text(encoding="utf-8"))
    assert set(data) >= {"systems", "golden_digest", "chunks_digest", "settings"}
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
