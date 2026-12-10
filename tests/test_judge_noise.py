"""Run-to-run noise of the judge (P2b): the same prompts again, never served from the judge's own cache."""

import json
from dataclasses import replace

import httpx
import pytest

from evals.judge.gemini import BudgetExceeded, GeminiClient, JudgeCache
from evals.judge.noise import build_client, run
from evals.judge.schema import Example, Labels, Passage


def _ex(id):
    return Example(
        id=id, source_id="v0-001", split="dev", kind="real", perturbation="", question="Q?", answer="A [1].",
        passages=(Passage(1, "docs/a.md", "x", "text"),), reference=(Passage(0, "docs/a.md", "x", "ref"),),
        draft=None, human=None, blind=True, label_origin="llm_drafted", drafted_by="claude", reviewed_by="", status="draft",
    )


class _SaysNoToFaithful:
    cache_hits = 0
    model = "fake"
    live_calls = 2
    attempts = 2
    retried = 0

    def generate_json(self, prompt, schema):
        return {"unsupported_claims": ["x"], "faithful": False, "correctness_problems": [], "correct": True,
                "citation_problems": [], "citations_ok": True}


def test_the_noise_client_never_reads_the_judge_cache(tmp_path):
    client = build_client("k", "gemini-x", max_calls=5, resume=tmp_path / "judge-cache-noise-x.jsonl")
    assert client._cache.path == tmp_path / "judge-cache-noise-x.jsonl"


def test_noise_is_the_flip_rate_of_a_second_identical_run(tmp_path):
    baseline = {"a": Labels(True, True, True), "b": Labels(False, True, True)}
    out = tmp_path / "noise.json"
    run(_SaysNoToFaithful(), [_ex("a"), _ex("b")], baseline, out, "2026-12-10")
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["noise"]["n"] == 2 and data["noise"]["faithful"]["flips"] == 1 and data["noise"]["correct"]["flips"] == 0
    assert data["flipped_ids"] == ["a"] and data["meta"]["complete"] is True
    assert data["verdicts"] == {i: {"faithful": False, "correct": True, "citations_ok": True} for i in ("a", "b")}  # per metric, per answer


def _handler_failing_after(count):
    sent = []

    def handler(req):
        sent.append(1)
        if len(sent) > count:
            return httpx.Response(503)
        reply = {"unsupported_claims": [], "faithful": True, "correctness_problems": [], "correct": True,
                 "citation_problems": [], "citations_ok": True}
        return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": json.dumps(reply)}]}}]})

    return handler, sent


def _noise_client(handler, resume, max_calls):
    return GeminiClient(api_key="k", model="fake", http=httpx.Client(transport=httpx.MockTransport(handler)),
                        cache=JudgeCache(resume), max_calls=max_calls, min_interval=0, sleep=lambda s: None)


def test_a_stopped_noise_run_keeps_its_replies_and_a_rerun_asks_only_for_the_rest(tmp_path):
    resume, out = tmp_path / "judge-cache-noise-x.jsonl", tmp_path / "noise.json"
    examples = [_ex("a"), _ex("b"), _ex("c")]
    examples = [replace(e, question=f"Q {e.id}?") for e in examples]
    baseline = {e.id: Labels(True, True, True) for e in examples}
    handler, _ = _handler_failing_after(2)
    with pytest.raises(BudgetExceeded):
        run(_noise_client(handler, resume, max_calls=2), examples, baseline, out, "2026-12-10", resume=resume)
    assert not out.exists() and resume.exists()  # nothing that could pass for a result

    handler, sent = _handler_failing_after(99)
    run(_noise_client(handler, resume, max_calls=2), examples, baseline, out, "2026-12-11", resume=resume)
    data = json.loads(out.read_text(encoding="utf-8"))
    assert len(sent) == 1 and data["noise"]["n"] == 3 and data["meta"]["resumed_replies"] == 2
    assert data["meta"]["complete"] is True and not resume.exists()  # the next noise run must ask again


def test_a_noise_run_with_failed_items_says_it_is_incomplete_and_can_be_resumed(tmp_path):
    resume, out = tmp_path / "judge-cache-noise-x.jsonl", tmp_path / "noise.json"
    examples = [replace(_ex(i), question=f"Q {i}?") for i in ("a", "b")]
    handler, _ = _handler_failing_after(1)
    run(_noise_client(handler, resume, max_calls=9), examples, {i: Labels(True, True, True) for i in ("a", "b")},
        out, "2026-12-10", resume=resume)
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["meta"]["complete"] is False and data["noise"]["n"] == 1 and resume.exists()
