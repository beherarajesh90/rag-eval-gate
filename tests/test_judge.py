"""Judge prompt, verdicts and agreement statistics (P2b). A fake client stands in for Gemini."""

import pytest

from evals.judge import calibrate
from evals.judge.gemini import JudgeError
from evals.judge.judge import PROMPT_DIGEST, SCHEMA, Verdict, judge_example, render_prompt, run_judge
from evals.judge.rubric import RUBRIC_VERSION
from evals.judge.schema import Example, Labels, Passage


def _ex(id="j1", answer="Do it [1].", human=None):
    return Example(
        id=id, source_id="v0-001", split="dev", kind="real", perturbation="", question="How do I do it?", answer=answer,
        passages=(Passage(1, "docs/a.md", "x", "Passage one text."), Passage(2, "docs/b.md", "y", "Passage two text.")),
        reference=(Passage(0, "docs/a.md", "x", "Reference text."),), draft=Labels(True, True, True), human=human,
        blind=False, label_origin="llm_drafted", drafted_by="claude", reviewed_by="", status="draft",
        rubric_version=RUBRIC_VERSION if human else "",
    )


def _verdict(faithful=True, correct=True, citations_ok=True, **extra):
    return {"unsupported_claims": [] if faithful else ["x"], "faithful": faithful,
            "correctness_problems": [] if correct else ["y"], "correct": correct,
            "citation_problems": [] if citations_ok else ["z"], "citations_ok": citations_ok, **extra}


class _Fake:
    def __init__(self, replies):
        self.replies, self.prompts = list(replies), []

    def generate_json(self, prompt, schema):
        self.prompts.append(prompt)
        r = self.replies.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


def test_prompt_shows_question_answer_numbered_passages_and_reference_but_no_labels():
    p = render_prompt(_ex())
    for needle in ("How do I do it?", "Do it [1].", "[1] (docs/a.md#x)", "Passage one text.", "[2] (docs/b.md#y)", "Reference text."):
        assert needle in p
    assert "claude" not in p.lower() and "draft" not in p.lower()


def test_schema_asks_for_evidence_before_each_verdict():
    order = SCHEMA["propertyOrdering"]
    assert order.index("unsupported_claims") < order.index("faithful")
    assert order.index("correctness_problems") < order.index("correct")
    assert order.index("citation_problems") < order.index("citations_ok")
    assert set(SCHEMA["required"]) == set(order)


def test_judge_example_returns_labels_and_flags_a_verdict_that_contradicts_its_own_evidence():
    v = judge_example(_Fake([_verdict(False, True, True)]), _ex())
    assert v.labels == Labels(False, True, True) and not v.inconsistent and v.error == ""
    odd = judge_example(_Fake([{**_verdict(True), "unsupported_claims": ["a made-up fact"]}]), _ex())
    assert odd.inconsistent


def test_a_judge_error_becomes_an_unlabelled_verdict():
    v = judge_example(_Fake([JudgeError("Gemini returned HTTP 500")]), _ex())
    assert v.labels is None and "500" in v.error


def test_a_reply_missing_a_field_is_an_error_not_a_guess():
    v = judge_example(_Fake([{"faithful": True}]), _ex())
    assert v.labels is None and "missing" in v.error


def test_run_judge_stops_on_a_rate_limit_and_keeps_what_it_has():
    fake = _Fake([_verdict(), JudgeError("Gemini returned HTTP 429", rate_limited=True), _verdict()])
    out = run_judge(fake, [_ex("a"), _ex("b"), _ex("c")])
    assert [v.id for v in out] == ["a", "b"] and out[1].error and len(fake.prompts) == 2


def test_prompt_digest_is_stable_text_hash():
    assert len(PROMPT_DIGEST) == 64


def test_kappa_perfect_chance_and_undefined_cases():
    assert calibrate.cohen_kappa([True, False, True, False], [True, False, True, False]) == 1.0
    assert calibrate.cohen_kappa([True, True, False, False], [True, False, True, False]) == 0.0
    assert calibrate.cohen_kappa([True, True, True], [True, True, True]) is None  # no variation: undefined


def test_a_judge_that_always_says_yes_gets_kappa_zero_despite_high_agreement():
    human = [True] * 9 + [False]
    judge = [True] * 10
    r = calibrate.agreement(human, judge)
    assert r["agreement"] == 0.9 and r["kappa"] == 0.0


def test_report_pairs_judge_with_human_labels_per_metric_and_skips_unlabelled():
    examples = [_ex("a", human=Labels(True, True, True)), _ex("b", human=Labels(False, True, True)), _ex("c")]
    verdicts = [Verdict("a", Labels(True, True, True), {}, False, ""), Verdict("b", Labels(True, True, True), {}, False, ""),
                Verdict("c", Labels(True, True, True), {}, False, "")]
    rep = calibrate.report(examples, verdicts)
    assert rep["n"] == 2 and rep["faithful"]["agreement"] == 0.5 and rep["correct"]["agreement"] == 1.0
    assert rep["faithful"]["confusion"] == {"tp": 1, "fp": 1, "fn": 0, "tn": 0}


def test_interval_on_kappa_is_reproducible():
    human = [True, False] * 10
    judge = [True, False] * 9 + [False, True]
    a, b = calibrate.agreement(human, judge), calibrate.agreement(human, judge)
    assert a["kappa_ci"] == b["kappa_ci"] and a["kappa_ci"][0] <= a["kappa"] <= a["kappa_ci"][1]


def test_report_rejects_unknown_ids_and_needs_matching_examples():
    with pytest.raises(KeyError):
        calibrate.report([_ex("a", human=Labels(True, True, True))], [Verdict("zzz", Labels(True, True, True), {}, False, "")])
