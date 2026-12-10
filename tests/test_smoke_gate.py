"""The generation and judge gate: what fails it, and what it refuses to compare."""

from evals.smoke.gate import gate

META = {"judge_model": "m", "judge_route": "gemini", "judge_prompt_digest": "p"}


def _payload(rows, **meta):
    return {"meta": META | meta, "per_question": rows}


def _rows(n=40, **override):
    base = {"answered": True, "gold_in_context": True, "cites_gold": True, "valid_citations": True,
            "abstained": None, "correct": True, "faithful": True, "citations_ok": True}
    return [{"id": f"q{i:02d}", "status": "ok", "metrics": dict(base)} for i in range(n)]


def _break(rows, metric, k):
    for r in rows[:k]:
        r["metrics"][metric] = False
    return rows


def test_an_unchanged_run_passes():
    ok, table = gate(_payload(_rows()), _payload(_rows()))
    assert ok and "pass" in table and "FAIL" not in table


def test_many_newly_wrong_answers_fail_and_one_does_not():
    assert gate(_payload(_rows()), _payload(_break(_rows(), "correct", 8)))[0] is False
    assert gate(_payload(_rows()), _payload(_break(_rows(), "correct", 1)))[0] is True


def test_faithful_and_citations_ok_are_reported_but_never_fail_the_gate():
    latest = _break(_break(_rows(), "faithful", 20), "citations_ok", 20)
    ok, table = gate(_payload(_rows()), _payload(latest))
    assert ok and "report only" in table


def test_an_item_that_did_not_run_or_went_missing_fails_closed():
    latest = _rows()
    latest[0] = {"id": "q00", "status": "not run", "reason": "no key"}
    ok, table = gate(_payload(_rows()), _payload(latest))
    assert not ok and "q00" in table
    assert gate(_payload(_rows()), _payload(_rows()[1:]))[0] is False


def test_a_different_judge_is_not_compared():
    for change in ({"judge_model": "other"}, {"judge_route": "openrouter"}, {"judge_prompt_digest": "q"}):
        ok, table = gate(_payload(_rows()), _payload(_rows(), **change))
        assert not ok and "refresh" in table


def test_a_miss_says_how_to_refresh_the_cache():
    latest = _rows()
    latest[0] = {"id": "q00", "status": "not run", "reason": "answer not cached"}
    table = gate(_payload(_rows()), _payload(latest))[1]
    assert "python -m evals.smoke.run --env-file .env" in table and "evals/smoke/cache/" in table
