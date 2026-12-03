"""Golden review tool, driven with scripted answers."""

import pytest

from evals.golden.schema import GoldenItem, GoldRef, read_items, write_items
from evals.review import review
from rag.types import Chunk

T = "docs/en/docs/tutorial/"
CHUNKS = [
    Chunk("c1", "fastapi", T + "cors.md", ("CORS", "Use CORSMiddleware"), "use-corsmiddleware", "u", "Use CORSMiddleware text"),
    Chunk("c2", "fastapi", T + "cors.md", ("CORS", "Steps"), "steps", "u", "Steps text"),
    Chunk("c3", "fastapi", T + "path-params.md", ("Path Parameters",), "path-parameters", "u", "Path text"),
]


def draft(id, gold=(T + "cors.md", "use-corsmiddleware")):
    return GoldenItem(id, "single-hop", f"Question {id}?", (GoldRef(*gold),), "doc", "dev", "llm_drafted", "claude", "sha")


def run(tmp_path, answers, items=None, pool=lambda q: []):
    path = tmp_path / "items.jsonl"
    write_items(items or [draft("q1"), draft("q2"), draft("q3")], path)
    it = iter(answers)
    shown: list[str] = []
    left = review(path, CHUNKS, ask=lambda prompt: next(it), show=shown.append, pool=pool)
    return read_items(path), left, "\n".join(shown)


def test_accept(tmp_path):
    items, left, out = run(tmp_path, ["a", "q"])
    assert (items[0].status, items[0].label_origin) == ("accepted", "human_reviewed")
    assert left == 2
    assert "3 to review, 0 accepted, 0 rejected" in out
    assert "Use CORSMiddleware text" in out


def test_add_pooled_section(tmp_path):
    items, _, out = run(tmp_path, ["+2", "q"], pool=lambda q: [CHUNKS[0], CHUNKS[1], CHUNKS[2]])
    assert items[0].gold == (GoldRef(T + "cors.md", "use-corsmiddleware"), GoldRef(T + "path-params.md", "path-parameters"))
    assert (items[0].status, items[0].label_origin) == ("accepted", "human_corrected")
    pool_part = out.split("Pool:", 1)[1].split("--- q2", 1)[0]
    assert "1. " + T + "cors.md#steps" in pool_part
    assert "#use-corsmiddleware" not in pool_part  # already gold, not listed


def test_edit_with_bad_anchor_is_refused(tmp_path):
    items, _, out = run(tmp_path, ["e", "", T + "cors.md#nope", "q"])
    assert items[0].status == "draft"
    assert "unknown gold" in out


def test_edit_good_anchor_is_corrected(tmp_path):
    items, _, _ = run(tmp_path, ["e", "New question?", T + "cors.md#steps", "q"])
    assert items[0].question == "New question?"
    assert items[0].gold == (GoldRef(T + "cors.md", "steps"),)
    assert (items[0].status, items[0].label_origin) == ("accepted", "human_corrected")


def test_reject_stores_reason(tmp_path):
    items, _, _ = run(tmp_path, ["r", "ambiguous", "q"])
    assert (items[0].status, items[0].review_note) == ("rejected", "ambiguous")


def test_quit_then_resume(tmp_path):
    path = tmp_path / "items.jsonl"
    run(tmp_path, ["a", "r", "dup", "q"])
    answers = iter(["a"])
    shown: list[str] = []
    left = review(path, CHUNKS, ask=lambda p: next(answers), show=shown.append)
    assert left == 0
    assert "Question q3?" in "\n".join(shown) and "Question q1?" not in "\n".join(shown)
    assert [i.status for i in read_items(path)] == ["accepted", "rejected", "accepted"]


def test_crash_keeps_earlier_decisions(tmp_path):
    path = tmp_path / "items.jsonl"
    write_items([draft("q1"), draft("q2")], path)
    answers = iter(["a"])

    def ask(prompt):
        try:
            return next(answers)
        except StopIteration:
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        review(path, CHUNKS, ask=ask, show=lambda s: None)
    assert [i.status for i in read_items(path)] == ["accepted", "draft"]
