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
    pq = lambda vals: [{"id": f"q{i}", "category": "single-hop", "recall@4": v} for i, v in enumerate(vals)]
    ablation = {"rows": [
        {"config": "heading", "system": "hybrid", "chunks": 10, "aggregate": {"dev": _agg(0.83)}, "per_question": pq([1, 1, 1, 1])},
        {"config": "heading", "system": "bm25", "chunks": 10, "aggregate": {"dev": _agg(0.5)}, "per_question": pq([0, 0, 1, 1])},
        {"config": "fixed", "system": "bm25", "chunks": 8, "aggregate": {"dev": _agg(0.75)}, "per_question": pq([1, 0, 1, 1])},
    ]}
    baseline["systems"]["served"]["aggregate"]["test"]["multi-hop"] = {"n": 6, "all_gold@10": [0.0, 0.0, 0.0]}
    baseline["systems"]["hybrid"] = {"aggregate": {"test": _agg(0.85) | {"multi-hop": {"n": 6, "all_gold@10": [0.5, 0.167, 0.833]}}}}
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


def test_ablation_delta_compares_the_same_system_on_heading_chunks():
    rows = {(r["config"], r["system"]): r for r in sm.build(*_tiny())["ablation"]}
    assert rows[("heading", "bm25")]["delta_recall@4"] is None  # each system's own reference
    assert rows[("fixed", "bm25")]["delta_recall@4"][0] == 0.25  # against heading bm25, not heading hybrid


def test_summary_carries_multi_hop_all_gold_for_served_and_hybrid():
    mh = sm.build(*_tiny())["retrieval"]["test"]["multi_hop"]
    assert mh["n"] == 6 and mh["systems"]["served"] == [0.0, 0.0, 0.0] and mh["systems"]["hybrid"] == [0.5, 0.167, 0.833]


def test_confirmation_names_the_pick_in_words():
    baseline, dev, test, ablation = _tiny()
    test["stages"]["confirm"]["pipeline"] = {"dense": "bge-small", "sparse": "bm25s", "fusion": "dense-only", "rerank": "none"}
    assert sm.build(baseline, dev, test, ablation)["bakeoff"]["confirm"]["pick"] == "bge-small, dense alone, no reranker"


def test_not_run_reason_drops_a_repeated_status():
    baseline, dev, test, ablation = _tiny()
    dev["stages"]["dense"]["rows"]["h"]["reason"] = "RuntimeError: m: HTTP 422: HTTP 422: rejected"
    rows = {r["name"]: r for r in sm.build(baseline, dev, test, ablation)["bakeoff"]["stages"][0]["rows"]}
    assert rows["h"]["reason"] == "RuntimeError: m: HTTP 422: rejected"


def test_committed_summary_is_current():
    """A stale summary misreports /evals."""
    built = sm.build_from_files(ROOT / "evals" / "results")
    committed = json.loads((ROOT / "frontend" / "src" / "data" / "evals-summary.json").read_text(encoding="utf-8"))
    assert committed == json.loads(json.dumps(built))


def test_summary_rounds_nested_deltas():
    baseline, dev, test, ablation = _tiny()
    test["stages"]["confirm"]["vs_served"] = {"recall@4": [0.027027027, -0.081081081, 0.162162162]}
    assert sm.build(baseline, dev, test, ablation)["bakeoff"]["confirm"]["vs_served"]["recall@4"] == [0.027, -0.081, 0.162]


def test_summary_carries_paired_test_deltas_from_the_committed_baseline():
    """The README's paired differences must come from a command (`python -m evals.summary`)."""
    paired = sm.build_from_files()["retrieval"]["test"]["paired"]
    assert paired["served-bm25"]["mrr@10"] == [0.12, 0.022, 0.224]
    assert paired["served-bm25"]["recall@4"] == [0.135, 0.0, 0.27]
    assert paired["hybrid-bm25"]["recall@4"] == [0.108, 0.027, 0.216]
    assert paired["served-hybrid"]["recall@4"] == [0.027, -0.081, 0.162]


def test_summary_splits_test_recall_by_question_wording():
    by = sm.build_from_files()["retrieval"]["test"]["by_phrasing"]
    assert by["doc"]["n"] == 19 and by["paraphrase"]["n"] == 18
    assert by["doc"]["systems"]["served"] == [1.0, 1.0, 1.0]
    assert by["paraphrase"]["systems"]["served"] == [0.722, 0.5, 0.889]
    assert by["paraphrase"]["systems"]["bm25"] == [0.556, 0.333, 0.778]


def test_summary_without_per_question_rows_has_no_paired_section():
    s = sm.build(*_tiny())
    assert "paired" not in s["retrieval"]["test"] and "by_phrasing" not in s["retrieval"]["test"]


def test_summary_carries_the_judge_agreement_the_calibration_report_states():
    """The same figures as the v2 table in docs/judge-calibration.md."""
    j = sm.build_from_files()["judge"]
    assert j["model"] == "gemini-3.1-flash-lite" and j["n"] == 122 and j["real_n"] == 80
    m = {r["metric"]: r for r in j["metrics"]}
    assert m["faithful"]["kappa"]["gemma"] == [0.515, 0.36, 0.671]
    assert m["correct"]["kappa"]["gemma"] == [0.857, 0.735, 0.954]
    assert m["citations_ok"]["kappa"]["deepseek"] == [0.383, 0.224, 0.544]
    assert m["faithful"]["caught"] == {"gemma": [28, 49], "deepseek": [29, 56]}
    assert m["faithful"]["real_yes"] == {"judge": 0.9, "gemma": 0.688, "deepseek": 0.662}


def test_summary_carries_the_gate_baseline_and_the_bad_change_it_failed():
    s = sm.build_from_files()
    g = s["gate"]
    rows = {r["metric"]: r for r in g["answers"]}
    assert rows["cites_gold"] == {"metric": "cites_gold", "n": 47, "value": 0.723, "gated": True}
    assert rows["correct"]["value"] == 0.872 and rows["faithful"]["gated"] is False
    demo = g["demo"]
    assert demo["pull_request"].endswith("/pull/1") and demo["smoke"] == {"not_run": 29, "of": 52}
    # the "before" column of the demonstration is the committed retrieval baseline
    served = s["retrieval"]["dev"]["systems"]["served"], s["retrieval"]["test"]["systems"]["served"]
    n = s["retrieval"]["dev"]["n"], s["retrieval"]["test"]["n"]
    for metric, row in demo["retrieval"]["metrics"].items():
        assert abs((served[0][metric][0] * n[0] + served[1][metric][0] * n[1]) / sum(n) - row["before"]) < 0.002
        assert row["delta"][2] < 0 and abs(row["after"] - row["before"] - row["delta"][0]) < 0.002


def test_summary_without_judge_or_gate_inputs_omits_them():
    s = sm.build(*_tiny())
    assert "judge" not in s and "gate" not in s


def test_the_site_gets_the_corpus_pin_from_the_committed_chunks():
    from evals.summary import CORPUS_TARGET, corpus_summary
    from rag.fetch_docs import FASTAPI_SHA

    found = corpus_summary()
    assert found["commit"] == FASTAPI_SHA and found["passages"] == 1193
    assert json.loads(CORPUS_TARGET.read_text(encoding="utf-8")) == found, "stale: run python -m evals.summary"
