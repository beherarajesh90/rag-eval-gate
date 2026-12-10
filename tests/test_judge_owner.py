"""Owner labels against the judge and the LLM labelers (P2b): committed files only, no model call."""

import json
from dataclasses import replace

import pytest

from evals.judge.judge import PROMPT_DIGEST
from evals.judge.owner_report import main, owner_report, stored_labels
from evals.judge.rubric import RUBRIC_VERSION
from evals.judge.schema import Example, Labels, Passage, write_examples

YES = Labels(True, True, True)
NO = Labels(False, False, False)


def _ex(id, split="test", human=None, blind=False, draft=YES, **kw):
    base = dict(
        id=id, source_id="v0-001", split=split, kind="real", perturbation="", question=f"Q {id}?", answer=f"A {id} [1].",
        passages=(Passage(1, "docs/a.md", "x", "P"),), reference=(Passage(0, "docs/a.md", "x", "R"),),
        draft=None if blind else draft, human=human, blind=blind, label_origin="human_written" if human else "llm_drafted",
        drafted_by="claude", reviewed_by="owner" if human else "", status="accepted" if human else "draft",
        rubric_version=RUBRIC_VERSION if human else "",
    )
    base.update(kw)
    return Example(**base)


def test_judge_and_labelers_are_each_measured_against_the_owner_labels():
    examples = [_ex("a", human=YES), _ex("b", human=NO), _ex("c")]  # c is not labelled yet
    out = owner_report(examples, {"judge": {"a": YES, "b": YES, "c": YES}, "gemma": {"a": YES, "b": NO, "c": NO}}, drafts={})
    test = out["test"]
    assert (test["total"], test["labelled"]) == (3, 2)
    assert test["against_owner"]["judge"]["n"] == 2 and test["against_owner"]["judge"]["faithful"]["agreement"] == 0.5
    assert test["against_owner"]["gemma"]["faithful"]["agreement"] == 1.0
    assert test["against_owner"]["judge"]["faithful"]["human_true_rate"] == 0.5


def test_labels_from_another_rubric_and_rejected_examples_are_left_out_and_counted():
    examples = [_ex("a", human=YES), _ex("old", human=NO, rubric_version="v1"), _ex("bad", status="rejected")]
    test = owner_report(examples, {"judge": {"a": YES, "old": YES, "bad": YES}}, drafts={})["test"]
    assert (test["total"], test["labelled"], test["rejected"], test["skipped_other_rubric"]) == (2, 1, 1, 1)
    assert test["against_owner"]["judge"]["n"] == 1


def test_splits_are_reported_apart_and_a_split_with_no_labels_has_no_figures():
    out = owner_report([_ex("a", human=YES), _ex("d", split="dev")], {"judge": {"a": YES, "d": YES}}, drafts={})
    assert out["test"]["labelled"] == 1 and out["dev"]["labelled"] == 0
    assert out["dev"]["against_owner"] == {"judge": {"n": 0}} and "blind_against_claude_drafts" not in out["dev"]


def test_blind_labels_are_compared_with_claude_drafts_and_corrections_are_counted():
    examples = [
        _ex("blind", human=NO, blind=True),
        _ex("kept", human=YES, label_origin="human_reviewed"),
        _ex("changed", human=NO, label_origin="human_corrected"),
        _ex("hidden", human=YES),  # labelled with drafts hidden
    ]
    test = owner_report(examples, {}, drafts={"blind": YES, "kept": YES})["test"]
    assert test["blind"] == 1
    assert test["origins"] == {"human_corrected": 1, "human_reviewed": 1, "human_written": 2}
    assert test["blind_against_claude_drafts"]["n"] == 1 and test["blind_against_claude_drafts"]["faithful"]["agreement"] == 0.0
    assert test["corrected_when_draft_shown"] == {"corrected": 1, "shown": 2}


def _result_file(path, digest, verdicts):
    rows = [{"id": i, "labels": None if v is None else {"faithful": v, "correct": v, "citations_ok": v}} for i, v in verdicts.items()]
    path.write_text(json.dumps({"meta": {"prompt_digest": digest}, "verdicts": rows}), encoding="utf-8")


def test_stored_labels_skips_failed_verdicts_and_refuses_another_prompt(tmp_path):
    _result_file(tmp_path / "x-dev.json", PROMPT_DIGEST, {"a": True, "failed": None})
    _result_file(tmp_path / "x-test.json", PROMPT_DIGEST, {"b": False})
    assert stored_labels(tmp_path, "x") == {"a": YES, "b": NO}
    _result_file(tmp_path / "x-test.json", "0" * 64, {"b": False})
    with pytest.raises(ValueError, match="different prompt"):
        stored_labels(tmp_path, "x")


def test_the_command_reads_the_committed_results_and_never_writes_to_the_examples(tmp_path, capsys):
    path = tmp_path / "e.jsonl"
    write_examples([_ex("j-v0-001", human=YES)], path)
    before = path.read_bytes()
    out = tmp_path / "report.json"
    assert main(["--examples", str(path), "--out", str(out)]) == 0
    assert path.read_bytes() == before
    report = json.loads(out.read_text(encoding="utf-8"))
    assert set(report["test"]["against_owner"]) == {"judge", "gemma", "deepseek"}
    assert report["test"]["labelled"] == 1
    assert "1 of 1" in capsys.readouterr().out


def test_the_command_says_so_when_there_are_no_labels(tmp_path, capsys):
    path = tmp_path / "e.jsonl"
    write_examples([_ex("j-v0-001")], path)
    assert main(["--examples", str(path)]) == 0
    assert "no owner labels yet" in capsys.readouterr().out


def test_real_answers_are_also_reported_without_the_built_negatives():
    examples = [_ex("a", human=YES), _ex("built", human=NO, kind="perturbed", perturbation="wrong_fact")]
    test = owner_report(examples, {"judge": {"a": YES, "built": NO}}, drafts={})["test"]
    assert test["against_owner"]["judge"]["n"] == 2
    assert test["real"]["labelled"] == 1 and test["real"]["against_owner"]["judge"]["n"] == 1
    assert test["real"]["against_owner"]["judge"]["faithful"]["human_true_rate"] == 1.0


def test_kappa_is_withheld_when_the_owner_gave_one_answer_throughout():
    examples = [_ex("a", human=Labels(False, True, True)), _ex("b", human=Labels(True, True, False))]
    figures = owner_report(examples, {"judge": {"a": YES, "b": NO}}, drafts={})["test"]["against_owner"]["judge"]
    assert figures["correct"]["kappa"] is None and figures["correct"]["kappa_ci"] is None
    assert figures["correct"]["kappa_note"] == "your labels are all yes"
    assert figures["faithful"]["kappa"] is not None and "kappa_note" not in figures["faithful"]


def test_the_report_carries_the_test_split_caveat():
    assert "not a clean held-out result" in owner_report([_ex("a", human=YES)], {}, drafts={})["caveat"]
