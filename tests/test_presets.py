"""Saved answers for the homepage example questions (P4): zero quota, instant while the backend sleeps."""

import json

import pytest

import evals.presets as pr
from evals.golden.schema import DEV_ONLY_QUESTIONS
from rag.config import Settings
from rag.generate import ABSTAIN_TEXT
from rag.types import Chunk, Hit


def _chunk(i: int) -> Chunk:
    return Chunk(id=f"c{i}", project="fastapi", source=f"docs/en/docs/p{i}.md", heading_path=("P",), anchor=f"a{i}",
                 url=f"https://fastapi.tiangolo.com/p{i}/#a{i}", text=f"passage {i}")


class FakeRetriever:
    def search(self, query, k, project=None):
        return [Hit(chunk=_chunk(i), score=1.0 - i / 10, rank=i + 1) for i in range(k)]


class FakeLLM:
    def __init__(self, deltas=("Use X ", "[1]."), fail=False):
        self.deltas, self.fail = deltas, fail

    def stream(self, messages):
        from rag.llm import LLMError

        if self.fail:
            raise LLMError("provider down")
        yield from self.deltas


def test_build_entry_keeps_raw_events():
    e = pr.build_entry("How?", FakeRetriever(), FakeLLM(), k=2)
    assert e["question"] == "How?" and e["answer"] == "Use X [1]." and e["cited"] == [1]
    assert [c["n"] for c in e["citations"]] == [1, 2] and e["citations"][0]["url"].endswith("#a0")


@pytest.mark.parametrize("llm", [FakeLLM(fail=True), FakeLLM(deltas=(ABSTAIN_TEXT,)), FakeLLM(deltas=("No citation here.",))])
def test_build_entry_refuses_errors_abstentions_and_uncited_answers(llm):
    with pytest.raises(pr.PresetError):
        pr.build_entry("How?", FakeRetriever(), llm, k=2)


def _committed() -> dict:
    return json.loads(pr.TARGET.read_text(encoding="utf-8"))


def test_committed_presets_are_the_dev_only_example_questions():
    data = _committed()
    questions = [e["question"] for e in data["answers"]]
    assert questions == list(pr.PRESET_QUESTIONS)
    assert set(questions) <= set(DEV_ONLY_QUESTIONS)  # never a held-out test question


def test_committed_presets_match_what_is_served():
    """Fails when chunks, prompt, model or context settings change. Regenerate with
    `python -m evals.presets --env-file .env` (needs GROQ_API_KEY and QDRANT_URL)."""
    meta = _committed()["meta"]
    assert meta == {**meta, **pr.current_meta(Settings())}, "stale: run python -m evals.presets --env-file .env"
    assert meta["retrieval"] == "dense" and meta["generated_at"] and meta["commit"]


def test_committed_answers_cite_their_own_passages():
    for e in _committed()["answers"]:
        ns = {c["n"] for c in e["citations"]}
        assert e["answer"].strip() and e["answer"].strip() != ABSTAIN_TEXT
        assert e["cited"] and set(e["cited"]) <= ns
