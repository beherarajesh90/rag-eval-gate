"""Labeler-versus-labeler comparison (P2b, D21, D23): kappa per metric, and a disagreement list that never exposes blind examples."""

import json
from pathlib import Path

from evals.judge.compare_labels import compare
from evals.judge.schema import Example, Labels, Passage, read_examples


def _ex(id, blind=False):
    return Example(
        id=id, source_id="v0-001", split="dev", kind="real", perturbation="", question="Q?", answer="A [1].",
        passages=(Passage(1, "docs/a.md", "x", "text"),), reference=(Passage(0, "docs/a.md", "x", "ref"),),
        draft=None if blind else Labels(True, True, True), human=None, blind=blind, label_origin="llm_drafted",
        drafted_by="claude", reviewed_by="", status="draft",
    )


YES = {"faithful": True, "correct": True, "citations_ok": True}
NO_FAITHFUL = {"faithful": False, "correct": True, "citations_ok": True}


def test_lists_disagreements_with_the_metrics_that_differ():
    r = compare([_ex("a"), _ex("b")], {"a": YES, "b": YES}, {"a": YES, "b": NO_FAITHFUL})
    assert [d["id"] for d in r["disagreements"]] == ["b"] and r["disagreements"][0]["differs_on"] == ["faithful"]
    assert r["n"] == 2 and r["blind_dropped"] == 0


def test_a_blind_example_is_counted_but_never_listed():
    r = compare([_ex("a"), _ex("blind-one", blind=True)], {"a": YES, "blind-one": YES}, {"a": YES, "blind-one": NO_FAITHFUL})
    assert r["disagreements"] == [] and r["blind_dropped"] == 1
    assert "blind-one" not in json.dumps(r["disagreements"])


def test_reports_kappa_and_raw_agreement_per_metric():
    ids = [f"e{i}" for i in range(6)]
    drafts = {i: dict(YES) for i in ids}
    gemma = {i: dict(YES) for i in ids}
    gemma["e0"] = NO_FAITHFUL
    r = compare([_ex(i) for i in ids], drafts, gemma)
    assert abs(r["per_metric"]["faithful"]["agreement"] - 5 / 6) < 1e-9
    assert r["per_metric"]["correct"]["agreement"] == 1.0


def test_the_committed_disagreement_file_has_no_blind_ids():
    v0 = Path(__file__).resolve().parents[1] / "evals" / "judge" / "v0"
    blind = {e.id for e in read_examples(v0 / "examples.jsonl") if e.blind}
    listed = {d["id"] for d in json.loads((v0 / "disagreements.json").read_text(encoding="utf-8"))}
    assert blind and not (blind & listed)


def test_each_row_names_the_two_labelers_it_compares():
    r = compare([_ex("a")], {"a": YES}, {"a": NO_FAITHFUL}, names=("deepseek", "gemma"))
    row = r["disagreements"][0]
    assert row["deepseek"] == YES and row["gemma"] == NO_FAITHFUL and "claude_draft" not in row
