"""Owner labelling tool for judge examples (P2b): blind first, draft hidden for blind, one line per answer."""

import io
import sys

from evals.judge.label import label, main
from evals.judge.rubric import RUBRIC_VERSION
from evals.judge.schema import Example, Labels, Passage, read_examples, write_examples


def _ex(id, blind=False, draft=Labels(True, True, True), **kw):
    base = dict(
        id=id, source_id="v0-001", split="dev", kind="real", perturbation="", question=f"Q {id}?", answer=f"A {id} [1].",
        passages=(Passage(1, "docs/a.md", "x", "P" * 800),), reference=(Passage(0, "docs/a.md", "x", "R" * 800),),
        draft=None if blind else draft, human=None, blind=blind, label_origin="llm_drafted", drafted_by="claude",
        reviewed_by="", status="draft",
    )
    base.update(kw)
    return Example(**base)


def _run(tmp_path, examples, answers, notes=None):
    path = tmp_path / "e.jsonl"
    write_examples(examples, path)
    it = iter(answers)
    shown: list[str] = []
    left = label(path, ask=lambda prompt: next(it), show=shown.append, notes=notes or {})
    return left, read_examples(path), "\n".join(shown)


def test_blind_examples_come_first_and_show_no_draft(tmp_path):
    left, out, shown = _run(tmp_path, [_ex("a"), _ex("b", blind=True)], ["yyn", "yyy"], notes={"a": "looks fine"})
    assert shown.index("Q b?") < shown.index("Q a?")
    blind_part = shown.split("Q a?")[0]
    assert "draft" not in blind_part.lower() and "looks fine" not in blind_part
    assert left == 0 and {e.id: e.human for e in out} == {"a": Labels(True, True, True), "b": Labels(True, True, False)}


def test_enter_accepts_the_draft_but_not_for_a_blind_example(tmp_path, monkeypatch):
    monkeypatch.setattr("evals.judge.label.DRAFT_RUBRIC_VERSION", RUBRIC_VERSION)  # drafts written under the current rules
    left, out, shown = _run(tmp_path, [_ex("a", draft=Labels(True, False, True)), _ex("b", blind=True)], ["", "ynn", ""])
    by = {e.id: e for e in out}
    assert by["b"].human == Labels(True, False, False)
    assert by["a"].human == Labels(True, False, True) and by["a"].label_origin == "human_reviewed" and by["a"].status == "accepted"
    assert "needs y or n" in shown


def test_origin_records_whether_the_owner_changed_the_draft_or_labelled_blind(tmp_path):
    _, out, _ = _run(tmp_path, [_ex("a"), _ex("b", blind=True)], ["yyy", "ynn"])
    by = {e.id: e for e in out}
    assert by["a"].label_origin == "human_corrected" and by["b"].label_origin == "human_written"
    assert by["a"].reviewed_by == "owner"


def test_each_decision_is_saved_at_once_and_quit_resumes_later(tmp_path):
    left, out, _ = _run(tmp_path, [_ex("a"), _ex("b"), _ex("c")], ["yyy", "q"])
    assert left == 2 and [e.status for e in out] == ["accepted", "draft", "draft"]
    path = tmp_path / "e.jsonl"
    it = iter(["yyy", "yyy"])
    assert label(path, ask=lambda p: next(it), show=lambda s: None, notes={}) == 0


def test_skip_leaves_the_example_for_later_and_x_rejects_it(tmp_path):
    left, out, _ = _run(tmp_path, [_ex("a"), _ex("b")], ["s", "x"])
    by = {e.id: e for e in out}
    assert by["a"].status == "draft" and by["b"].status == "rejected" and left == 1


def test_bad_input_asks_again_and_p_shows_the_full_passage(tmp_path):
    left, out, shown = _run(tmp_path, [_ex("a")], ["yy", "yyq", "p", "yyy"])
    assert left == 0 and "P" * 800 in shown and "R" * 800 in shown


def _leaky(id, kind, perturbation):
    return _ex(id, kind=kind, perturbation=perturbation, question="How do I do it?", answer="Do it like this [1].")


def test_nothing_shown_reveals_the_kind_of_example_or_its_id(tmp_path):
    examples = [_leaky("j-v0-001", "real", ""), _leaky("j-v0-001-wrong_fact", "perturbed", "wrong_fact"),
                _leaky("j-v0-002-miscited", "perturbed", "miscited"), _leaky("j-v0-003-off_question", "perturbed", "off_question"),
                _leaky("j-v0-004-unsupported", "perturbed", "unsupported")]
    _, _, shown = _run(tmp_path, examples, ["yyy"] * 5)
    low = shown.lower()
    for word in ("perturbed", "wrong_fact", "unsupported", "miscited", "off_question", "j-v0-"):
        assert word not in low, word


def test_order_is_shuffled_but_stable_and_blind_ones_still_come_first(tmp_path):
    examples = [_ex(f"j{i}", blind=i % 3 == 0, draft=Labels(True, True, True)) for i in range(12)]
    _, _, shown1 = _run(tmp_path, examples, ["yyy"] * 12)
    order1 = [line for line in shown1.splitlines() if line.startswith("Q ")]
    blind_ids = [f"Q j{i}?" for i in range(12) if i % 3 == 0]
    file_order = blind_ids + [f"Q j{i}?" for i in range(12) if i % 3 != 0]
    assert order1 != file_order  # shuffled, not file order
    assert set(order1[: len(blind_ids)]) == set(blind_ids)
    (tmp_path / "again").mkdir()
    _, _, shown2 = _run(tmp_path / "again", examples, ["yyy"] * 12)
    assert [line for line in shown2.splitlines() if line.startswith("Q ")] == order1


def test_the_label_rules_are_shown_at_the_start_and_on_request_and_match_the_judge_prompt(tmp_path):
    from evals.judge.judge import PROMPT_TEMPLATE
    from evals.judge.rubric import RUBRIC

    _, _, shown = _run(tmp_path, [_ex("a")], ["h", "yyy"])
    assert shown.count(RUBRIC) == 2  # once at the start, once for h
    assert RUBRIC in PROMPT_TEMPLATE


def test_enter_does_not_accept_a_draft_written_under_older_rules(tmp_path):
    left, out, shown = _run(tmp_path, [_ex("a", draft=Labels(False, True, True))], ["", "yyy"])
    assert out[0].human == Labels(True, True, True) and out[0].label_origin == "human_corrected"
    assert "needs y or n" in shown and left == 0


def test_every_owner_label_records_the_rubric_version_it_was_made_under(tmp_path):
    _, out, _ = _run(tmp_path, [_ex("a"), _ex("b", blind=True)], ["yyy", "yyn"])
    assert [e.rubric_version for e in out] == [RUBRIC_VERSION, RUBRIC_VERSION]


def test_one_split_can_be_labelled_with_every_draft_hidden(tmp_path):
    path = tmp_path / "e.jsonl"
    write_examples([_ex("a", split="test"), _ex("b"), _ex("c", split="test", blind=True)], path)
    it = iter(["", "yyy", "ynn"])  # Enter must not accept a draft that is not shown
    shown: list[str] = []
    left = label(path, ask=lambda p: next(it), show=shown.append, notes={"a": "a note"}, split="test", drafts=False)
    text = "\n".join(shown)
    assert "Claude's draft" not in text and "a note" not in text and "Q b?" not in text and "2 of 2" in text
    out = {e.id: e for e in read_examples(path)}
    assert left == 0 and out["b"].status == "draft"
    assert {out[i].label_origin for i in ("a", "c")} == {"human_written"}


def test_the_command_prints_fullwidth_citation_markers_on_a_console_that_is_not_utf8(tmp_path, monkeypatch):
    path = tmp_path / "e.jsonl"
    write_examples([_ex("a", answer="See 【1】.")], path)
    raw = io.BytesIO()
    monkeypatch.setattr("sys.stdout", io.TextIOWrapper(raw, encoding="cp1252"))
    monkeypatch.setattr("builtins.input", lambda prompt="": "q")
    assert main([str(path), "--no-drafts", "--drafts", str(tmp_path / "none.json")]) == 0
    sys.stdout.flush()
    assert "【1】".encode() in raw.getvalue()
