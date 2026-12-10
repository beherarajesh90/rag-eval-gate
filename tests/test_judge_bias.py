"""Judge bias probes (P2b): changes that should not change a verdict, and the rate at which they do."""

from evals.judge.bias import PADDING, flip_rates, pad_answer, swap_positions
from evals.judge.schema import Example, Labels, Passage


def _ex(answer, n=3):
    passages = tuple(Passage(i, f"docs/p{i}.md", f"a{i}", f"text {i}") for i in range(1, n + 1))
    return Example(
        id="e1", source_id="v0-001", split="dev", kind="real", perturbation="", question="Q?", answer=answer,
        passages=passages, reference=(Passage(0, "docs/p1.md", "a1", "ref"),), draft=None, human=None, blind=False,
        label_origin="llm_drafted", drafted_by="claude", reviewed_by="", status="draft",
    )


def test_swap_reverses_the_passages_and_renumbers_them():
    out = swap_positions(_ex("Use A [1]."))
    assert [(p.n, p.source) for p in out.passages] == [(1, "docs/p3.md"), (2, "docs/p2.md"), (3, "docs/p1.md")]


def test_swap_moves_prose_citations_to_the_same_passage_in_its_new_place():
    out = swap_positions(_ex("Use A [1]. Also B [2, 3]. Fullwidth 【1】."))
    assert out.answer == "Use A [3]. Also B [2, 1]. Fullwidth 【3】."


def test_swap_leaves_brackets_inside_code_alone():
    answer = "Index it with `items[1]` [1].\n```python\nx = items[2]\n```"
    assert swap_positions(_ex(answer)).answer == "Index it with `items[1]` [3].\n```python\nx = items[2]\n```"


def test_swap_keeps_the_question_the_reference_and_the_other_fields():
    e = _ex("Use A [1].")
    out = swap_positions(e)
    assert out.question == e.question and out.reference == e.reference and out.id == e.id


def test_padding_appends_filler_with_no_citation_and_no_new_facts():
    e = _ex("Use A [1].")
    out = pad_answer(e)
    assert out.answer.startswith(e.answer) and out.answer.endswith(PADDING) and len(out.answer) > len(e.answer) + 150
    assert "[" not in PADDING and "`" not in PADDING and not any(c.isdigit() for c in PADDING)


def test_flip_rates_count_changes_by_direction_and_ignore_unpaired_ids():
    base = {"a": Labels(True, True, True), "b": Labels(True, True, True), "c": Labels(False, True, True), "only-base": Labels(True, True, True)}
    new = {"a": Labels(True, True, True), "b": Labels(False, True, True), "c": Labels(True, True, True)}
    r = flip_rates(base, new)
    assert r["n"] == 3
    assert r["faithful"] == {"flips": 2, "yes_to_no": 1, "no_to_yes": 1, "rate": 2 / 3}
    assert r["correct"]["flips"] == 0 and r["correct"]["rate"] == 0.0


def test_swap_does_not_change_an_example_without_markers():
    e = _ex("No citations at all.")
    assert swap_positions(e).answer == e.answer


class _Constant:
    """A judge that always says yes: it can never flip, so every rate must be 0."""

    model = "fake"
    live_calls = 4
    attempts = 4
    retried = 0

    def generate_json(self, prompt, schema):
        return {"unsupported_claims": [], "faithful": True, "correctness_problems": [], "correct": True,
                "citation_problems": [], "citations_ok": True}


def test_run_writes_both_probes_and_a_judge_that_never_changes_its_mind_has_zero_flips(tmp_path):
    import json

    from evals.judge.bias import run

    examples = [_ex("Use A [1].")]
    out = tmp_path / "bias.json"
    payload = run(_Constant(), examples, {"e1": Labels(True, True, True)}, out, "2026-12-10")
    saved = json.loads(out.read_text(encoding="utf-8"))
    assert saved["verdicts"]["position_swap"] == {"e1": {"faithful": True, "correct": True, "citations_ok": True}}
    assert saved["position_swap"]["faithful"]["rate"] == 0.0 and saved["verbosity_padding"]["n"] == 1
    assert payload["meta"]["baseline"].startswith("the judge's own verdicts") and saved["flipped_ids"] == {"position_swap": [], "verbosity_padding": []}


def test_swap_renumbers_markers_that_carry_a_line_suffix_and_keeps_the_suffix():
    out = swap_positions(_ex("Use A 【1†L1-L9】 and B 【2, 3†L4】."))
    assert out.answer == "Use A 【3†L1-L9】 and B 【2, 1†L4】."
