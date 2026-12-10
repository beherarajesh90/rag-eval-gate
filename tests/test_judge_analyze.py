"""Judge analysis that needs no human: recall on rule-built negatives, and a paired kappa difference (P2b)."""

from evals.judge.analyze import negative_recall, paired_kappa_difference
from evals.judge.schema import Example, Labels, Passage


def _ex(id, perturbation):
    return Example(
        id=id, source_id="v0-001", split="dev", kind="perturbed" if perturbation else "real", perturbation=perturbation,
        question="Q?", answer="A [1].", passages=(Passage(1, "docs/a.md", "x", "text"),),
        reference=(Passage(0, "docs/a.md", "x", "ref"),), draft=None, human=None, blind=False, label_origin="llm_drafted",
        drafted_by="claude", reviewed_by="", status="draft",
    )


def test_negative_recall_counts_how_often_the_judge_rejects_what_was_built_to_be_wrong():
    examples = [_ex("m1", "miscited"), _ex("m2", "miscited"), _ex("m3", "miscited"), _ex("o1", "off_question"), _ex("r1", "")]
    verdicts = {
        "m1": Labels(True, True, False), "m2": Labels(True, True, True), "m3": Labels(True, True, False),
        "o1": Labels(True, False, True), "r1": Labels(True, True, True),
    }
    r = negative_recall(examples, verdicts)
    assert r["miscited"] == {"caught": 2, "total": 3, "metric": "citations_ok"}
    assert r["off_question"] == {"caught": 1, "total": 1, "metric": "correct"}


def test_negative_recall_skips_examples_the_judge_did_not_label():
    r = negative_recall([_ex("m1", "miscited"), _ex("m2", "miscited")], {"m1": Labels(True, True, False)})
    assert r["miscited"]["total"] == 1


def test_paired_difference_is_zero_for_identical_judges_and_positive_for_a_better_one():
    ref = [True, False] * 20
    good = list(ref)
    bad = [True] * 40
    same = paired_kappa_difference(ref, good, good)
    assert same["difference"] == 0 and same["ci"] == [0.0, 0.0]
    better = paired_kappa_difference(ref, good, bad)
    assert better["difference"] > 0.9 and better["ci"][0] > 0


def test_paired_rate_difference_separates_a_clear_gap_and_not_an_identical_one():
    from evals.judge.analyze import paired_rate_difference

    same = [True] * 5 + [False] * 115
    r = paired_rate_difference(same, same)
    assert r["difference"] == 0 and r["ci"] == [0.0, 0.0]
    many = [True] * 40 + [False] * 80
    none = [False] * 120
    r = paired_rate_difference(many, none)
    assert r["difference"] == round(40 / 120, 4) and r["ci"][0] > 0


def test_a_wider_level_gives_a_wider_interval():
    from evals.judge.analyze import paired_rate_difference

    a, b = [True] * 12 + [False] * 108, [True] * 2 + [False] * 118
    narrow, wide = paired_rate_difference(a, b), paired_rate_difference(a, b, level=0.992)
    assert wide["ci"][0] < narrow["ci"][0] and wide["ci"][1] >= narrow["ci"][1]


def test_read_bias_applies_the_rule_per_metric_and_probe():
    from evals.judge.analyze import read_bias

    yes = {"faithful": True, "correct": True, "citations_ok": True}
    no_faithful = {**yes, "faithful": False}
    ids = [f"e{i:03d}" for i in range(100)]
    base = {i: yes for i in ids}
    noise = {i: yes for i in ids}
    probes = {"position_swap": {i: (no_faithful if n < 30 else yes) for n, i in enumerate(ids)}}
    r = read_bias(base, noise, probes)
    assert r["position_swap"]["faithful"]["separated"] and r["position_swap"]["faithful"]["flips"] == 30
    assert r["position_swap"]["faithful"]["noise_flips"] == 0 and not r["position_swap"]["correct"]["separated"]
