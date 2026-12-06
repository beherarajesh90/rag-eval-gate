"""Generation eval (P2a): deterministic checks on answers to the golden questions. No judge model."""

import json

import evals.generation as gen
from evals.golden.schema import GoldenItem, GoldRef
from rag.generate import ABSTAIN_TEXT
from rag.llm import LLMError
from rag.types import Chunk, Hit


def _item(id="q1", category="single-hop", gold=(("docs/a.md", "x"),), split="dev"):
    return GoldenItem(id=id, category=category, question=f"question {id}?", gold=tuple(GoldRef(*g) for g in gold),
                      phrasing="doc", split=split, label_origin="llm_reviewed", drafted_by="t", docs_version="v")


def _passages(*refs):
    return [{"n": n, "source": s, "anchor": a} for n, (s, a) in enumerate(refs, start=1)]


def test_answer_citing_the_gold_section_scores_as_grounded():
    r = gen.score_item(_item(), "Do it like this [2].", _passages(("docs/b.md", "y"), ("docs/a.md", "x")), [2])
    assert r["answered"] and r["gold_in_context"] and r["cites_gold"] and r["valid_citations"] and r["cited_any"]


def test_answer_citing_only_other_passages_is_not_grounded_in_gold():
    r = gen.score_item(_item(), "Do it like this [1].", _passages(("docs/b.md", "y"), ("docs/a.md", "x")), [1])
    assert r["gold_in_context"] and not r["cites_gold"]


def test_gold_missing_from_context_is_recorded():
    r = gen.score_item(_item(), "It depends [1].", _passages(("docs/b.md", "y")), [1])
    assert not r["gold_in_context"] and not r["cites_gold"]


def test_multi_hop_needs_every_gold_section():
    item = _item(category="multi-hop", gold=(("docs/a.md", "x"), ("docs/c.md", "z")))
    ps = _passages(("docs/a.md", "x"), ("docs/c.md", "z"))
    assert gen.score_item(item, "Both [1][2].", ps, [1, 2])["cites_gold"]
    assert not gen.score_item(item, "Only one [1].", ps, [1])["cites_gold"]


def test_single_hop_accepts_any_listed_gold_section():
    item = _item(gold=(("docs/a.md", "x"), ("docs/c.md", "z")))
    assert gen.score_item(item, "See [1].", _passages(("docs/c.md", "z")), [1])["cites_gold"]


def test_abstention_is_detected_and_a_made_up_citation_number_is_invalid():
    r = gen.score_item(_item(category="unanswerable", gold=()), ABSTAIN_TEXT, _passages(("docs/b.md", "y")), [])
    assert r["abstained"] and not r["answered"]
    bad = gen.score_item(_item(), "See [5].", _passages(("docs/a.md", "x")), [])
    assert not bad["valid_citations"]


def test_code_brackets_are_not_citations():
    r = gen.score_item(_item(), "Use `items[3]` here [1].\n```python\nx[4]\n```", _passages(("docs/a.md", "x")), [1])
    assert r["valid_citations"]


def test_summary_reports_rates_with_intervals_per_split():
    rows = [
        {"split": "test", "category": "single-hop", "scores": {"answered": True, "gold_in_context": True, "cites_gold": True,
                                                              "valid_citations": True, "cited_any": True, "abstained": False}},
        {"split": "test", "category": "single-hop", "scores": {"answered": True, "gold_in_context": True, "cites_gold": False,
                                                              "valid_citations": True, "cited_any": True, "abstained": False}},
        {"split": "test", "category": "unanswerable", "scores": {"answered": False, "gold_in_context": False, "cites_gold": False,
                                                                "valid_citations": True, "cited_any": False, "abstained": True}},
        {"split": "dev", "category": "single-hop", "scores": {"answered": True, "gold_in_context": False, "cites_gold": False,
                                                             "valid_citations": True, "cited_any": True, "abstained": False}},
    ]
    s = gen.summarize(rows)
    assert s["test"]["answerable"]["n"] == 2
    assert s["test"]["answerable"]["cites_gold"][0] == 0.5
    assert s["test"]["unanswerable"]["n"] == 1 and s["test"]["unanswerable"]["abstained"][0] == 1.0
    assert s["dev"]["answerable"]["n"] == 1
    lo, hi = s["test"]["answerable"]["cites_gold"][1:]
    assert 0 <= lo <= 0.5 <= hi <= 1


class _Retriever:
    def search(self, query, k, project=None):
        c = Chunk(id="c", project="fastapi", source="docs/a.md", heading_path=("A",), anchor="x",
                  url="https://fastapi.tiangolo.com/a/#x", text="passage text")
        return [Hit(chunk=c, score=1.0, rank=1)]


class _LLM:
    def __init__(self, fail=False):
        self.fail, self.calls = fail, 0

    def stream(self, messages):
        self.calls += 1
        if self.fail:
            raise LLMError("rate limited")
        yield "Do it [1]."


def test_run_item_records_answer_passages_and_scores():
    r = gen.run_item(_item(), _Retriever(), _LLM(), k=4)
    assert r["status"] == "ok" and r["answer"] == "Do it [1]." and r["cited"] == [1]
    assert r["passages"][0]["source"] == "docs/a.md" and r["scores"]["cites_gold"]


def test_run_item_marks_provider_errors_not_run():
    r = gen.run_item(_item(), _Retriever(), _LLM(fail=True), k=4)
    assert r["status"] == "not run" and "rate limited" in r["reason"]


def test_resume_reuses_finished_items_with_the_same_setup(tmp_path):
    meta = {"model": "m", "prompt_digest": "p", "chunks_digest": "c"}
    out = tmp_path / "g.json"
    out.write_text(json.dumps({"meta": meta, "items": [{"id": "q1", "status": "ok"}, {"id": "q2", "status": "not run"}]}))
    assert set(gen.reusable(out, meta)) == {"q1"}
    assert gen.reusable(out, {**meta, "model": "other"}) == {}


def test_typographic_apostrophe_in_an_abstention_still_counts():
    curly = ABSTAIN_TEXT.replace("'", "\u2019")
    assert gen.score_item(_item(category="unanswerable", gold=()), curly, [], [])["abstained"]


def test_rescore_recomputes_scores_and_citations_from_the_saved_answer():
    saved = {"id": "q1", "status": "ok", "answer": "Use `x[1]` here [2].", "passages": _passages(("docs/b.md", "y"), ("docs/a.md", "x")),
             "cited": [1, 2], "scores": {"cites_gold": False}}
    r = gen.rescore(_item(), saved)
    assert r["cited"] == [2] and r["scores"]["cites_gold"] and r["id"] == "q1"


def test_summary_splits_answerable_results_by_phrasing():
    def row(phrasing, answered, cites):
        return {"split": "test", "category": "single-hop", "phrasing": phrasing,
                "scores": {"answered": answered, "gold_in_context": answered, "cites_gold": cites, "valid_citations": True,
                           "cited_any": answered, "abstained": not answered}}
    s = gen.summarize([row("doc", True, True), row("doc", True, True), row("paraphrase", False, False),
                       row("paraphrase", True, False)])
    by = s["all"]["answerable"]["by_phrasing"]
    assert by["doc"]["n"] == 2 and by["doc"]["cites_gold"][0] == 1.0
    assert by["doc"]["gold_in_context"][0] == 1.0 and by["paraphrase"]["gold_in_context"][0] == 0.5
    assert by["paraphrase"]["n"] == 2 and by["paraphrase"]["answered"][0] == 0.5 and by["paraphrase"]["cites_gold"][0] == 0.0
