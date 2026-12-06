"""Building judge examples from saved generation results (P2b)."""

import pytest

import evals.judge.build_examples as b
from evals.golden.schema import GoldenItem, GoldRef
from evals.judge.schema import Example, Labels, Passage, validate
from rag.types import Chunk, Hit


def _chunk(src, anchor, text):
    return Chunk(id=f"{src}#{anchor}", project="fastapi", source=src, heading_path=("H",), anchor=anchor,
                 url=f"https://x/{anchor}", text=text)


A, B, C = _chunk("docs/a.md", "a", "Alpha text."), _chunk("docs/b.md", "b", "Beta text."), _chunk("docs/c.md", "c", "Gamma text.")


class _Retriever:
    def __init__(self, chunks):
        self.chunks = chunks

    def search(self, query, k, project=None):
        return [Hit(chunk=c, score=1.0, rank=i) for i, c in enumerate(self.chunks[:k], start=1)]


def _item(id="v0-001", gold=(("docs/a.md", "a"),), split="dev", category="single-hop"):
    return GoldenItem(id=id, category=category, question=f"Q {id}?", gold=tuple(GoldRef(*g) for g in gold),
                      phrasing="doc", split=split, label_origin="llm_reviewed", drafted_by="t", docs_version="v")


def _row(item, answer="Alpha [1] and beta [2].", refs=(("docs/a.md", "a"), ("docs/b.md", "b"))):
    return {"id": item.id, "status": "ok", "answer": answer,
            "passages": [{"n": i, "source": s, "anchor": a} for i, (s, a) in enumerate(refs, start=1)],
            "scores": {"answered": True}}


def test_passage_text_is_rebuilt_when_retrieval_matches_the_saved_order():
    item = _item()
    ps = b.rebuild_passages(item, _row(item), _Retriever([A, B]), k=4)
    assert ps == (Passage(1, "docs/a.md", "a", "Alpha text."), Passage(2, "docs/b.md", "b", "Beta text."))


def test_a_retrieval_mismatch_stops_the_build():
    item = _item()
    with pytest.raises(ValueError, match="v0-001"):
        b.rebuild_passages(item, _row(item), _Retriever([B, A]), k=4)


def test_reference_is_the_text_of_each_gold_section():
    item = _item(gold=(("docs/a.md", "a"), ("docs/c.md", "c")), category="multi-hop")
    ref = b.reference_for(item, [A, B, C])
    assert [(p.source, p.anchor, p.text) for p in ref] == [("docs/a.md", "a", "Alpha text."), ("docs/c.md", "c", "Gamma text.")]


def _real(id="v0-001", answer="Alpha [1]. Beta [2].", split="dev", gold=(("docs/a.md", "a"),)):
    item = _item(id=id, split=split, gold=gold)
    ps = (Passage(1, "docs/a.md", "a", "Alpha text."), Passage(2, "docs/b.md", "b", "Beta text."), Passage(3, "docs/c.md", "c", "Gamma text."))
    return b.real_example(item, answer, ps, b.reference_for(item, [A, B, C]))


def test_real_example_is_pending_a_draft():
    e = _real()
    assert e.kind == "real" and e.draft is None and e.status == "draft" and e.split == "dev" and e.source_id == "v0-001"


def test_miscited_points_each_citation_at_a_passage_that_was_not_cited():
    e = b.miscite(_real(answer="Alpha [1]. Beta [2]."))
    assert e.kind == "perturbed" and e.perturbation == "miscited"
    assert e.answer == "Alpha [3]. Beta [3]." and e.id == "j-v0-001-miscited" and e.draft is None
    assert b.PERTURBATION_DRAFTS["miscited"] == {"faithful": True, "correct": True, "citations_ok": False}
    assert b.PERTURBATION_DRAFTS["off_question"] == {"faithful": True, "correct": False, "citations_ok": True}


def test_miscite_skips_answers_with_no_free_passage_or_no_prose_citation():
    assert b.miscite(_real(answer="No citation here.")) is None
    all_cited = _real(answer="One [1]. Two [2]. Three [3].")
    assert b.miscite(all_cited) is None


def test_miscite_leaves_brackets_inside_code_alone():
    e = b.miscite(_real(answer="Use `x[1]` [1].\n```python\ny[2]\n```"))
    assert e.answer.startswith("Use `x[1]` [2].") and "y[2]" in e.answer


def test_off_question_pairs_a_question_with_another_items_answer_and_passages():
    one, two = _real("v0-001", gold=(("docs/a.md", "a"),)), _real("v0-002", answer="Gamma [3].", gold=(("docs/c.md", "c"),))
    e = b.off_question(one, two)
    assert e.perturbation == "off_question" and e.question == one.question and e.answer == two.answer
    assert e.passages == two.passages and e.reference == one.reference
    assert e.split == "dev" and e.source_id == "v0-001"


def test_off_question_refuses_a_cross_split_or_overlapping_pair():
    one, other_split = _real("v0-001"), _real("v0-002", split="test", gold=(("docs/c.md", "c"),))
    assert b.off_question(one, other_split) is None
    assert b.off_question(one, _real("v0-003", gold=(("docs/a.md", "a"),))) is None


def test_apply_drafts_fills_labels_and_hides_them_for_the_blind_subset():
    examples = [_real("v0-001"), _real("v0-002", gold=(("docs/b.md", "b"),))]
    drafts = {e.id: {"faithful": True, "correct": True, "citations_ok": True} for e in examples}
    out = b.apply_drafts(examples, drafts, blind_ids={examples[1].id})
    assert out[0].draft == Labels(True, True, True) and not out[0].blind
    assert out[1].draft is None and out[1].blind
    assert validate(out) == []


def test_apply_drafts_fails_on_a_missing_draft():
    with pytest.raises(KeyError):
        b.apply_drafts([_real()], {}, blind_ids=set())


def test_blind_subset_is_a_seeded_third_of_the_ids():
    ids = [f"j{i}" for i in range(30)]
    first, again = b.pick_blind(ids, seed=0), b.pick_blind(ids, seed=0)
    assert first == again and len(first) == 10 and first <= set(ids)
