"""Golden v0: the committed items and the drafting worksheet."""

from collections import Counter
from pathlib import Path

import pytest

from evals.golden.schema import DEV_ONLY_QUESTIONS, corpus_sections, read_items, split_problems, validate
from evals.golden.worksheet import EXCLUDED, sample_sections, worksheet
from rag.build_chunks import read_chunks

ROOT = Path(__file__).resolve().parents[1]
ITEMS = ROOT / "evals" / "golden" / "v0" / "items.jsonl"
CHUNKS = read_chunks(ROOT / "data" / "chunks.jsonl")


@pytest.fixture(scope="module")
def items():
    return read_items(ITEMS)


def test_items_are_valid(items):
    assert validate(items, corpus_sections(CHUNKS)) == []
    assert split_problems(items, DEV_ONLY_QUESTIONS) == []


def test_counts(items):
    # Review changes status, question and gold, never category or phrasing.
    assert len(items) == 100
    assert Counter(i.category for i in items) == {"single-hop": 70, "multi-hop": 20, "unanswerable": 10}
    answerable = [i for i in items if i.category != "unanswerable"]
    assert Counter(i.phrasing for i in answerable) == {"doc": 45, "paraphrase": 45}
    assert [i.id for i in items] == [f"v0-{n:03d}" for n in range(1, 101)]
    splits = Counter(i.split for i in items)
    assert 35 <= splits["dev"] <= 65 and 35 <= splits["test"] <= 65


def test_worksheet_is_deterministic_and_skips_excluded():
    first = worksheet(CHUNKS, n=30, seed=0)
    assert first == worksheet(CHUNKS, n=30, seed=0)
    picked = sample_sections(CHUNKS, n=90, seed=0)
    assert len(picked) == 90
    sources = [s.source for s in picked]
    assert max(Counter(sources).values()) <= 2
    for s in sources:
        name = s.rsplit("/", 1)[-1]
        assert not name.startswith("_")
        assert not any(s.endswith(e) or (e.endswith("*") and name.startswith(e[:-1])) for e in EXCLUDED)
    assert all(len(s.text) >= 200 for s in picked)


def test_golden_v0_is_fully_reviewed(items):
    assert [i.id for i in items if i.status == "draft"] == []
    accepted = [i for i in items if i.status == "accepted"]
    assert sum(i.category != "unanswerable" for i in accepted) >= 60
    reviewed = {"llm_reviewed", "llm_corrected", "human_reviewed", "human_corrected", "human_written"}
    assert all(i.label_origin in reviewed and i.reviewed_by for i in accepted)
