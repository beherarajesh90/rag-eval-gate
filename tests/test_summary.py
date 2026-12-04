"""The small results summary the /evals page reads (P5)."""

import json
from pathlib import Path

import evals.summary as sm

ROOT = Path(__file__).resolve().parents[1]


def _agg(v):
    return {"all": {"n": 3, "recall@4": [v, v - 0.1, v + 0.1], "mrr@10": [v, v, v], "ndcg@10": [v, v, v]}}


def _tiny():
    baseline = {"golden_digest": "g", "chunks_digest": "c", "systems": {
        "served": {"aggregate": {"dev": _agg(0.8), "test": _agg(0.9)}},
        "bm25": {"aggregate": {"dev": _agg(0.6), "test": _agg(0.7)}},
    }}
    row = lambda v: {"status": "ok", "evaluation": {"aggregate": {"dev": _agg(v)}}, "latency_ms": {"p50": 12.34, "p95": 20.0, "runtime": "cpu-1-thread"}}
    dev = {"stages": {
        "dense": {"rows": {"a": row(0.8), "b": row(0.85), "h": {"status": "not run", "reason": "KEY is not set"}},
                  "selection": {"winner": "a", "vs_winner": {"a": [0, 0, 0], "b": [0.05, -0.01, 0.1]}}, "cpu_winner": "a"},
    }}
    test = {"stages": {"confirm": {"pipeline": {"dense": "a"}, "rows": {"chosen": row(0.9) | {"evaluation": {"aggregate": {"test": _agg(0.9)}}}, "served": {"evaluation": {"aggregate": {"test": _agg(0.88)}}}},
                                   "vs_served": {"recall@4": [0.02, -0.08, 0.16]}}}}
    ablation = {"rows": [{"config": "heading", "system": "hybrid", "chunks": 10, "aggregate": {"dev": _agg(0.83)}, "delta": None}]}
    return baseline, dev, test, ablation


def test_summary_carries_served_retrieval_per_split():
    s = sm.build(*_tiny())
    assert s["served_system"] == "served"
    assert s["retrieval"]["test"]["systems"]["served"]["recall@4"] == [0.9, 0.8, 1.0]
    assert s["retrieval"]["test"]["n"] == 3 and s["golden_digest"] == "g"


def test_summary_bakeoff_rows_keep_winner_reason_and_latency():
    st = sm.build(*_tiny())["bakeoff"]["stages"][0]
    assert st["stage"] == "dense" and st["winner"] == "a"
    rows = {r["name"]: r for r in st["rows"]}
    assert rows["b"]["vs_winner"] == [0.05, -0.01, 0.1] and rows["b"]["latency_p50_ms"] == 12.3
    assert rows["h"] == {"name": "h", "status": "not run", "reason": "KEY is not set"}


def test_summary_confirmation_and_ablation():
    s = sm.build(*_tiny())
    assert s["bakeoff"]["confirm"]["vs_served"]["recall@4"] == [0.02, -0.08, 0.16]
    assert s["bakeoff"]["confirm"]["chosen"]["recall@4"] == [0.9, 0.8, 1.0]
    assert s["ablation"][0] == {"config": "heading", "system": "hybrid", "chunks": 10, "recall@4": [0.83, 0.73, 0.93], "mrr@10": [0.83, 0.83, 0.83], "delta_recall@4": None}


def test_committed_summary_is_current():
    """A stale summary misreports /evals."""
    built = sm.build_from_files(ROOT / "evals" / "results")
    committed = json.loads((ROOT / "frontend" / "src" / "data" / "evals-summary.json").read_text(encoding="utf-8"))
    assert committed == json.loads(json.dumps(built))


def test_summary_rounds_nested_deltas():
    baseline, dev, test, ablation = _tiny()
    test["stages"]["confirm"]["vs_served"] = {"recall@4": [0.027027027, -0.081081081, 0.162162162]}
    assert sm.build(baseline, dev, test, ablation)["bakeoff"]["confirm"]["vs_served"]["recall@4"] == [0.027, -0.081, 0.162]
