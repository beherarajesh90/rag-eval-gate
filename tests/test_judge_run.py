"""The judge runner writes a self-describing result file (P2b)."""

import json

from evals.judge.rubric import RUBRIC_VERSION
from evals.judge.run_judge import run
from evals.judge.schema import Example, Labels, Passage


def _ex(id, split="dev", human=None, version=RUBRIC_VERSION):
    return Example(
        id=id, source_id="v0-001", split=split, kind="real", perturbation="", question="Q?", answer="A [1].",
        passages=(Passage(1, "docs/a.md", "x", "text"),), reference=(Passage(0, "docs/a.md", "x", "ref"),),
        draft=Labels(True, True, True), human=human, blind=False, label_origin="llm_drafted", drafted_by="claude",
        reviewed_by="", status="accepted" if human else "draft", rubric_version=version if human else "",
    )


class _Fake:
    model = "fake-model"
    live_calls = 2
    cache_hits = 0
    attempts = 5
    retried = 3
    tokens_in = 10
    tokens_out = 4

    def generate_json(self, prompt, schema):
        return {"unsupported_claims": [], "faithful": True, "correctness_problems": [], "correct": True,
                "citation_problems": [], "citations_ok": True}


def test_result_file_records_model_prompt_digest_verdicts_and_agreement_with_the_owner(tmp_path):
    out = tmp_path / "r.json"
    examples = [_ex("a", human=Labels(True, True, True)), _ex("b", human=Labels(False, True, True)), _ex("c")]
    summary = run(_Fake(), examples, split="dev", out=out, today="2026-12-06")
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["meta"]["model"] == "fake-model" and len(data["meta"]["prompt_digest"]) == 64 and data["meta"]["run_at"] == "2026-12-06"
    assert data["meta"]["reference"] == "owner labels" and data["meta"]["live_calls"] == 2
    assert data["meta"]["attempts"] == 5 and data["meta"]["retried"] == 3  # the cap counts attempts, so the file shows them
    assert [v["id"] for v in data["verdicts"]] == ["a", "b", "c"]
    assert data["agreement"]["n"] == 2 and summary["agreement"]["faithful"]["agreement"] == 0.5


def test_without_owner_labels_the_file_says_so_and_reports_no_agreement(tmp_path):
    out = tmp_path / "r.json"
    run(_Fake(), [_ex("a")], split="dev", out=out, today="2026-12-06")
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["agreement"] == {"n": 0} and data["meta"]["reference"] == "none: no owner labels yet"


def test_only_the_asked_split_is_judged(tmp_path):
    out = tmp_path / "r.json"
    run(_Fake(), [_ex("a", "dev"), _ex("b", "test")], split="dev", out=out, today="2026-12-06")
    assert [v["id"] for v in json.loads(out.read_text(encoding="utf-8"))["verdicts"]] == ["a"]


GEMMA = "Gemma 4 31B labels (LLM labels, no human review)"


def test_an_llm_reference_is_named_in_the_file_and_never_called_owner_labels(tmp_path):
    out = tmp_path / "r.json"
    reference = {"a": Labels(True, True, True), "b": Labels(False, True, True)}
    run(_Fake(), [_ex("a"), _ex("b"), _ex("c")], split="dev", out=out, today="2026-12-09", reference=reference, reference_name=GEMMA)
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["meta"]["reference"] == GEMMA and "owner" not in data["meta"]["reference"]
    assert data["agreement"]["n"] == 2 and data["agreement"]["faithful"]["agreement"] == 0.5


def test_owner_labels_are_not_used_when_a_reference_is_given(tmp_path):
    out = tmp_path / "r.json"
    ex = _ex("a", human=Labels(False, False, False))
    run(_Fake(), [ex], split="dev", out=out, today="2026-12-09", reference={"a": Labels(True, True, True)}, reference_name=GEMMA)
    assert json.loads(out.read_text(encoding="utf-8"))["agreement"]["faithful"]["agreement"] == 1.0


def test_owner_labels_made_under_another_rubric_are_left_out_and_counted(tmp_path):
    out = tmp_path / "r.json"
    examples = [_ex("a", human=Labels(True, True, True)), _ex("old", human=Labels(False, False, False), version="v1")]
    run(_Fake(), examples, split="dev", out=out, today="2026-12-10")
    agreement = json.loads(out.read_text(encoding="utf-8"))["agreement"]
    assert agreement["n"] == 1 and agreement["skipped_other_rubric"] == 1 and agreement["faithful"]["agreement"] == 1.0


def test_a_paid_provider_run_records_what_it_cost_and_who_served_it(tmp_path):
    class Paid(_Fake):
        model = "vendor/flash"
        cost_usd = 0.012345
        providers = {"b-host", "a-host"}

    out = tmp_path / "r.json"
    run(Paid(), [_ex("a")], split="dev", out=out, today="2026-12-10")
    meta = json.loads(out.read_text(encoding="utf-8"))["meta"]
    assert meta["cost_usd"] == 0.012345 and meta["providers"] == ["a-host", "b-host"]
