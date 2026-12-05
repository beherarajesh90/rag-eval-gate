"""Thumbs-down ratings become review candidates for the golden set (P6)."""

import json
import uuid

import pytest

import evals.promote_failure as pf
from rag.generate import ABSTAIN_TEXT


def _rec(rating="down", question="How do I stream a file?", answer="Use X [1].", created="2026-12-05T10:00:00+00:00", **kw):
    return {"answer_id": kw.pop("answer_id", str(uuid.uuid4())), "rating": rating, "question": question, "answer": answer,
            "retrieved": ["docs/en/docs/a.md#x"], "cited": ["docs/en/docs/a.md#x"], "retrieval": "dense",
            "model": "m", "commit": "abc", "created_at": created, **kw}


def test_only_thumbs_down_become_candidates_oldest_first():
    late = _rec(question="Why is my dependency called twice?", created="2026-12-05T11:00:00+00:00")
    early = _rec(created="2026-12-05T09:00:00+00:00")
    out = pf.candidates([_rec(rating="up"), late, early], existing_ids=set(), golden_questions=set())
    assert [c["feedback_id"] for c in out] == [early["answer_id"], late["answer_id"]]


def test_candidate_carries_what_a_reviewer_needs_and_an_empty_gold():
    r = _rec(question="Reply to [email]: how do I stream a file?")
    c = pf.candidates([r], existing_ids=set(), golden_questions=set())[0]
    assert c["question"] == r["question"] and c["answer"] == r["answer"]
    assert c["retrieved"] == r["retrieved"] and c["cited"] == r["cited"] and c["retrieval"] == "dense"
    assert c["gold"] == [] and c["status"] == "draft" and c["label_origin"] == "human_written"
    assert c["redacted"] is True and c["abstained"] is False


def test_abstentions_are_flagged():
    c = pf.candidates([_rec(answer=ABSTAIN_TEXT)], existing_ids=set(), golden_questions=set())[0]
    assert c["abstained"] is True


def test_known_feedback_and_existing_golden_questions_are_skipped():
    seen = _rec()
    dup = _rec(question="  how do I  STREAM a file? ")
    out = pf.candidates([seen, dup], existing_ids={seen["answer_id"]}, golden_questions={pf.norm("How do I stream a file?")})
    assert out == []


def test_main_appends_only_new_candidates(tmp_path):
    out = tmp_path / "candidates.jsonl"
    golden = tmp_path / "items.jsonl"
    golden.write_text("", encoding="utf-8")
    first, second = _rec(), _rec(question="Why is my dependency called twice?")
    assert pf.main(["--out", str(out), "--golden", str(golden)], records=[first]) == 0
    assert pf.main(["--out", str(out), "--golden", str(golden)], records=[first, second]) == 0
    lines = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert [c["feedback_id"] for c in lines] == [first["answer_id"], second["answer_id"]]


def test_reads_thumbs_down_from_the_feedback_collection(tmp_path):
    qdrant_client = pytest.importorskip("qdrant_client")
    from backend.feedback import QdrantFeedbackStore

    client = qdrant_client.QdrantClient(path=str(tmp_path / "q"))
    try:
        store = QdrantFeedbackStore(lambda: client)
        down, up = _rec(), _rec(rating="up")
        store.add(down)
        store.add(up)
        got = pf.fetch_feedback(client, rating="down", page=1)
        assert [r["answer_id"] for r in got] == [down["answer_id"]]
    finally:
        client.close()


def test_dev_only_questions_are_flagged():
    """The homepage example buttons are dev-only questions; one must never enter the test split."""
    out = pf.candidates([_rec(question="How do I enable CORS?"), _rec(question="Why is X slow?")], existing_ids=set(), golden_questions=set())
    assert [c["dev_only"] for c in out] == [True, False]
