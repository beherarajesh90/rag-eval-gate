"""Golden item schema: validation, splits and atomic writes."""

import os

import pytest

from evals.golden.schema import (
    DEV_ONLY_QUESTIONS,
    GoldenItem,
    GoldRef,
    assign_split,
    corpus_sections,
    read_items,
    split_problems,
    validate,
    write_items,
)
from rag.types import Chunk

T = "docs/en/docs/tutorial/"
SECTIONS = {(T + "cors.md", "use-corsmiddleware"), (T + "cors.md", "steps"), (T + "path-params.md", "path-parameters")}


def item(id="q001", category="single-hop", gold=((T + "cors.md", "use-corsmiddleware"),), split="dev", question="How?", **kw):
    return GoldenItem(
        id=id,
        category=category,
        question=question,
        gold=tuple(GoldRef(s, a) for s, a in gold),
        phrasing=kw.pop("phrasing", "doc"),
        split=split,
        label_origin=kw.pop("label_origin", "llm_drafted"),
        drafted_by="claude-sonnet-5-5",
        docs_version="sha",
        **kw,
    )


def test_round_trip(tmp_path):
    items = [item(), item(id="q002", category="unanswerable", gold=(), review_note="none")]
    write_items(items, tmp_path / "g.jsonl")
    assert read_items(tmp_path / "g.jsonl") == items
    assert (tmp_path / "g.jsonl").read_bytes().count(b"\r") == 0


def test_validate_reports_unknown_anchor_with_id():
    problems = validate([item(id="q007", gold=((T + "cors.md", "nope"),))], SECTIONS)
    assert problems == ["q007: unknown gold docs/en/docs/tutorial/cors.md#nope"]


def test_validate_rules():
    ok_alternatives = item(id="a", gold=((T + "cors.md", "use-corsmiddleware"), (T + "cors.md", "steps"), (T + "path-params.md", "path-parameters")))
    same_section = item(id="b", category="multi-hop", gold=((T + "cors.md", "steps"), (T + "cors.md", "steps")))
    one_page = item(id="c", category="multi-hop", gold=((T + "cors.md", "steps"), (T + "cors.md", "use-corsmiddleware")))
    no_gold = item(id="d", gold=())
    unanswerable_with_gold = item(id="e", category="unanswerable")
    bad_category = item(id="f", category="trivia")
    dup = item(id="a")
    problems = validate([ok_alternatives, same_section, one_page, no_gold, unanswerable_with_gold, bad_category, dup], SECTIONS)
    assert [p for p in problems if p.startswith("a:")] == ["a: duplicate id"]
    for prefix in ("b:", "c:", "d:", "e:", "f:"):
        assert any(p.startswith(prefix) for p in problems), prefix


def test_assign_split_is_deterministic_and_uses_both():
    sources = [f"{T}page{i}.md" for i in range(40)]
    first = [assign_split(s) for s in sources]
    assert first == [assign_split(s) for s in sources]
    assert set(first) == {"dev", "test"}


def test_split_problems():
    cors_on_test = item(id="x", question="  how do I enable  CORS? ", split="test")
    a = item(id="y", gold=((T + "path-params.md", "path-parameters"),), split="dev")
    b = item(id="z", gold=((T + "path-params.md", "path-parameters"),), split="test")
    problems = split_problems([cors_on_test, a, b], DEV_ONLY_QUESTIONS)
    assert any(p.startswith("x:") for p in problems)
    assert any("path-params.md" in p for p in problems)


def test_dev_only_matches_smoke_cases():
    from test_retrieval_smoke import CASES

    assert list(DEV_ONLY_QUESTIONS) == [q for q, _ in CASES]


def test_interrupted_write_keeps_previous_file(tmp_path, monkeypatch):
    path = tmp_path / "g.jsonl"
    write_items([item()], path)
    before = path.read_bytes()

    def boom(*args):
        raise OSError("disk full")

    monkeypatch.setattr(os, "replace", boom)
    with pytest.raises(OSError):
        write_items([item(), item(id="q002")], path)
    assert path.read_bytes() == before
    assert [p.name for p in tmp_path.iterdir()] == ["g.jsonl"]


def test_corpus_sections():
    c = Chunk("i", "fastapi", T + "cors.md", ("H",), "steps", "u", "t")
    assert corpus_sections([c, c]) == {(T + "cors.md", "steps")}
