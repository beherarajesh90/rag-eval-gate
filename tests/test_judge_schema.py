"""Judge examples (P2b): one binary label per answer per metric, drafted by Claude, decided by the owner."""

from dataclasses import replace

import pytest

from evals.judge.schema import (
    METRICS, Example, Labels, Passage, final_labels, read_examples, validate, write_examples,
)


def _ex(**kw):
    base = dict(
        id="j1", source_id="v0-001", split="dev", kind="real", perturbation="",
        question="How?", answer="Do it [1].",
        passages=(Passage(1, "docs/a.md", "x", "Do it like this."),),
        reference=(Passage(0, "docs/a.md", "x", "Do it like this."),),
        draft=Labels(True, True, True), human=None, blind=False,
        label_origin="llm_drafted", drafted_by="claude", reviewed_by="", status="draft",
    )
    base.update(kw)
    return Example(**base)


def test_metrics_are_the_three_binary_labels():
    assert METRICS == ("faithful", "correct", "citations_ok")


def test_round_trip_through_a_jsonl_file(tmp_path):
    path = tmp_path / "e.jsonl"
    items = [_ex(), _ex(id="j2", human=Labels(True, False, True), label_origin="human_corrected", status="accepted")]
    write_examples(items, path)
    assert read_examples(path) == items
    assert not list(tmp_path.glob("*.tmp"))


def test_final_label_is_the_human_one_when_present_else_none():
    assert final_labels(_ex()) is None
    assert final_labels(_ex(human=Labels(False, True, True))) == Labels(False, True, True)


def test_validate_accepts_a_good_example_and_flags_problems():
    assert validate([_ex()]) == []
    bad = [
        _ex(id="a"), _ex(id="a"),
        _ex(id="b", split="val"),
        _ex(id="c", kind="real", perturbation="wrong_fact"),
        _ex(id="d", kind="perturbed", perturbation=""),
        _ex(id="e", kind="perturbed", perturbation="nonsense"),
        _ex(id="f", answer=""),
        _ex(id="g", status="accepted", human=None),
        _ex(id="h", blind=True),
        _ex(id="i", blind=False, draft=None),
    ]
    joined = "\n".join(validate(bad))
    for needle in ("a: duplicate", "b: unknown split", "c: real", "d: perturbed", "e: unknown perturbation",
                   "f: empty answer", "g: accepted without human", "h: blind", "i: only blind"):
        assert needle in joined, needle


def test_a_blind_example_hides_its_draft():
    ok = _ex(blind=True, draft=None)
    assert validate([ok]) == []
    assert replace(ok, draft=Labels(True, True, True)).blind


@pytest.mark.parametrize("bad", ['{"id": "x"}', ""])
def test_reading_a_bad_line_fails_loudly(tmp_path, bad):
    path = tmp_path / "e.jsonl"
    path.write_text(bad + "\n", encoding="utf-8")
    if bad:
        with pytest.raises(Exception):
            read_examples(path)
    else:
        assert read_examples(path) == []
