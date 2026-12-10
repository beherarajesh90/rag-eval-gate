"""The smoke run: dev only, judged answers where there is an answer, and nothing silent when a call is refused."""

from evals.golden.schema import GoldenItem, GoldRef
from evals.judge.gemini import BudgetExceeded
from evals.smoke.run import run
from rag.generate import ABSTAIN_TEXT
from rag.types import Chunk, Hit

CHUNK = Chunk(id="c1", project="fastapi", source="a.md", heading_path=("A",), anchor="x", url="u", text="the passage")


class Retriever:
    def search(self, query, k, project=None):
        return [Hit(CHUNK, 1.0, 1)]


class Generator:
    def __init__(self, answer):
        self.answer = answer

    def stream(self, messages):
        yield self.answer


class Judge:
    def __init__(self, verdict=True):
        self.prompts = []
        self.verdict = verdict

    def generate_json(self, prompt, schema):
        if self.verdict is None:
            raise BudgetExceeded("cap")
        self.prompts.append(prompt)
        problems = [] if self.verdict else ["x"]
        return {"unsupported_claims": problems, "faithful": self.verdict, "correctness_problems": problems,
                "correct": self.verdict, "citation_problems": problems, "citations_ok": self.verdict}


def _item(id="q1", category="single-hop", split="dev"):
    gold = () if category == "unanswerable" else (GoldRef("a.md", "x"),)
    return GoldenItem(id=id, category=category, question="Q?", gold=gold, phrasing="doc", split=split,
                      label_origin="llm_drafted", drafted_by="claude", docs_version="v")


def _run(items, answer="Yes [1].", judge=None):
    return run(items, Retriever(), Generator(answer), judge or Judge(), [CHUNK], k=4)


def test_only_dev_items_run_and_an_answer_is_scored_by_rule_and_by_the_judge():
    rows = _run([_item(), _item("q2", split="test")])
    assert [r["id"] for r in rows] == ["q1"]
    assert rows[0]["status"] == "ok" and rows[0]["metrics"] == {
        "answered": True, "gold_in_context": True, "cites_gold": True, "valid_citations": True,
        "abstained": None, "correct": True, "faithful": True, "citations_ok": True}


def test_an_abstention_on_an_answerable_question_is_wrong_without_asking_the_judge():
    judge = Judge()
    m = _run([_item()], answer=ABSTAIN_TEXT, judge=judge)[0]["metrics"]
    assert m["correct"] is False and m["answered"] is False and m["valid_citations"] is None and judge.prompts == []


def test_an_unanswerable_question_is_scored_on_abstention_only():
    m = _run([_item(category="unanswerable")], answer=ABSTAIN_TEXT)[0]["metrics"]
    assert m["abstained"] is True and m["correct"] is None and m["answered"] is None


def test_a_refused_judge_call_is_reported_as_not_run():
    row = _run([_item()], judge=Judge(None))[0]
    assert row["status"] == "not run" and "cap" in row["reason"] and "metrics" not in row
