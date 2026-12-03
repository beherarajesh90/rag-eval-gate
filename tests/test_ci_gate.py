"""Retrieval gate: threshold AND paired-bootstrap significance (D7)."""

import pytest

from evals.ci_gate import gate, main


def results(values, system="hybrid", golden="g", chunks="c"):
    rows = [{"id": f"q{i}", "category": "single-hop", "recall@4": v, "mrr@10": v, "ndcg@10": v} for i, v in enumerate(values)]
    return {"systems": {system: {"per_question": rows}}, "golden_digest": golden, "chunks_digest": chunks}


BASE = results([1.0] * 30 + [0.0] * 10)


def test_identical_passes():
    ok, table = gate(BASE, BASE)
    assert ok and "recall@4" in table


def test_uniform_drop_fails():
    worse = results([1.0] * 26 + [0.0] * 14)  # 4 of 30 hits lost: drop 0.10
    ok, table = gate(BASE, worse)
    assert not ok and "FAIL" in table


def test_single_question_drop_passes():
    one = results([0.0] + [1.0] * 29 + [0.0] * 10)  # drop 0.025, interval includes 0
    assert gate(BASE, one)[0]
    big_one = {"systems": {"hybrid": {"per_question": [dict(r) for r in BASE["systems"]["hybrid"]["per_question"]]}}, "golden_digest": "g", "chunks_digest": "c"}
    for key in ("recall@4", "mrr@10", "ndcg@10"):
        big_one["systems"]["hybrid"]["per_question"][0][key] = 0.0
    assert gate(BASE, big_one)[0]


def test_small_uniform_drop_under_threshold_passes():
    base = results([0.5] * 40)
    slightly = results([0.46] * 40)
    assert gate(base, slightly)[0]


def test_digest_change_is_reported_not_failed():
    ok, table = gate(BASE, results([1.0] * 30 + [0.0] * 10, golden="other"))
    assert ok and "golden set changed" in table


def test_missing_system_raises():
    with pytest.raises(KeyError, match="dense"):
        gate(BASE, BASE, system="dense")


def test_main_exit_codes(tmp_path):
    import json

    b, w = tmp_path / "b.json", tmp_path / "w.json"
    b.write_text(json.dumps(BASE))
    w.write_text(json.dumps(results([1.0] * 26 + [0.0] * 14)))
    assert main([str(b), str(b)]) == 0
    assert main([str(b), str(w)]) == 1
