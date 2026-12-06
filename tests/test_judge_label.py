"""Owner labelling tool for judge examples (P2b): blind first, draft hidden for blind, one line per answer."""

from evals.judge.label import label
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


def test_enter_accepts_the_draft_but_not_for_a_blind_example(tmp_path):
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
