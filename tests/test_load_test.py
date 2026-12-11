"""The local load test counts what succeeded and how long it took, against a real server."""

from dataclasses import replace

from backend.app import create_app
from evals.load_test import percentile, run_load, serving
from tests.test_app import BASE, FakeIndex, FakeLLM


def _app(**limits):
    return create_app(replace(BASE, **limits), FakeIndex(), FakeLLM())


def test_percentile_is_the_nearest_rank():
    assert percentile([5, 1, 4, 2, 3], 50) == 3 and percentile([1, 2, 3, 4], 95) == 4 and percentile([], 50) == 0


def test_every_finished_answer_is_counted_with_its_timings():
    with serving(_app(per_ip_per_minute=1000, per_ip_per_day=1000, daily_cap=1000)) as url:
        result = run_load(url, ["How?", "Why?"], requests=12, concurrency=4)
    assert result["ok"] == 12 and result["failed"] == {}
    assert 0 < result["total_ms_p50"] <= result["total_ms_p95"] and result["requests_per_second"] > 0
    assert 0 < result["first_token_ms_p50"] <= result["total_ms_p50"]


def test_refusals_are_counted_as_failures_not_timings():
    with serving(_app(per_ip_per_minute=3)) as url:
        result = run_load(url, ["How?"], requests=8, concurrency=2)
    assert result["ok"] == 3 and result["failed"] == {"429": 5}
