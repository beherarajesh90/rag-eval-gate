"""Rubric v2 (D22): the owner-delegated rules, and guards so labels made under other rules are never mixed in."""

import json

import pytest

from evals.judge import bias, compare_labels
from evals.judge.judge import PROMPT_DIGEST, PROMPT_TEMPLATE
from evals.judge.rubric import RUBRIC, RUBRIC_VERSION


def test_the_rubric_accepts_the_fullwidth_marker_form():
    assert RUBRIC_VERSION == "v2"
    assert "【1】" in RUBRIC and "【1†L3-L5】" in RUBRIC and RUBRIC in PROMPT_TEMPLATE


def test_the_rubric_separates_code_claims_about_the_library_from_scaffolding():
    assert "parameter" in RUBRIC and "variable names" in RUBRIC
    assert "code included" not in PROMPT_TEMPLATE  # the old wording would contradict the scaffolding rule


def _write(path, digest):
    row = {"id": "a", "labels": {"faithful": True, "correct": True, "citations_ok": True},
           "raw": {"unsupported_claims": [], "correctness_problems": [], "citation_problems": []}}
    path.write_text(json.dumps({"meta": {"prompt_digest": digest}, "verdicts": [row]}), encoding="utf-8")


def test_gemma_labels_made_under_another_prompt_are_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(compare_labels, "V0", tmp_path)
    for split in ("dev", "test"):
        _write(tmp_path / f"gemma-labels-v2-{split}.json", "0" * 64)
    with pytest.raises(ValueError, match="different prompt"):
        compare_labels.gemma_labels()


def test_gemma_labels_made_under_this_prompt_load(tmp_path, monkeypatch):
    monkeypatch.setattr(compare_labels, "V0", tmp_path)
    for split in ("dev", "test"):
        _write(tmp_path / f"gemma-labels-v2-{split}.json", PROMPT_DIGEST)
    labels, _, digest = compare_labels.gemma_labels()
    assert labels["a"]["faithful"] and digest == PROMPT_DIGEST


def test_the_bias_probe_refuses_a_baseline_from_another_prompt(tmp_path, monkeypatch):
    monkeypatch.setattr(bias, "V0", tmp_path)
    for split in ("dev", "test"):
        _write(tmp_path / f"judge-v2-{split}-m.json", "0" * 64)
    with pytest.raises(ValueError, match="different prompt"):
        bias._baseline("m")
