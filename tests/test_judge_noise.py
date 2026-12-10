"""Run-to-run noise of the judge (P2b): the same prompts again, never served from or written to a cache."""

import json

from evals.judge.noise import build_client, run
from evals.judge.schema import Example, Labels, Passage


def _ex(id):
    return Example(
        id=id, source_id="v0-001", split="dev", kind="real", perturbation="", question="Q?", answer="A [1].",
        passages=(Passage(1, "docs/a.md", "x", "text"),), reference=(Passage(0, "docs/a.md", "x", "ref"),),
        draft=None, human=None, blind=True, label_origin="llm_drafted", drafted_by="claude", reviewed_by="", status="draft",
    )


class _SaysNoToFaithful:
    model = "fake"
    live_calls = 2
    attempts = 2
    retried = 0

    def generate_json(self, prompt, schema):
        return {"unsupported_claims": ["x"], "faithful": False, "correctness_problems": [], "correct": True,
                "citation_problems": [], "citations_ok": True}


def test_the_noise_client_has_no_cache_at_all():
    client = build_client("k", "gemini-x", max_calls=5)
    assert client._cache is None


def test_noise_is_the_flip_rate_of_a_second_identical_run(tmp_path):
    baseline = {"a": Labels(True, True, True), "b": Labels(False, True, True)}
    out = tmp_path / "noise.json"
    run(_SaysNoToFaithful(), [_ex("a"), _ex("b")], baseline, out, "2026-12-10")
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["noise"]["n"] == 2 and data["noise"]["faithful"]["flips"] == 1 and data["noise"]["correct"]["flips"] == 0
    assert data["flipped_ids"] == ["a"] and data["meta"]["cache"] == "none"
    assert data["verdicts"] == {i: {"faithful": False, "correct": True, "citations_ok": True} for i in ("a", "b")}  # per metric, per answer
