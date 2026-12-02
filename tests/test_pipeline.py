from collections.abc import Iterator

from rag.generate import ABSTAIN_TEXT
from rag.llm import LLMError
from rag.pipeline import EMPTY_ANSWER_MESSAGE, answer_stream
from rag.types import Chunk, Hit


def _hit(i: int, text: str = "body text") -> Hit:
    c = Chunk(f"c{i}", "fastapi", f"docs/en/docs/p{i}.md", (f"H{i}",), f"a{i}", f"https://x/p{i}/#a{i}", text)
    return Hit(chunk=c, score=1.0, rank=i + 1)


class FakeIndex:
    def __init__(self, hits: list[Hit]):
        self.hits = hits
        self.calls: list[tuple] = []

    def search(self, query: str, k: int, project: str | None = None) -> list[Hit]:
        self.calls.append((query, k, project))
        return self.hits[:k]


class FakeLLM:
    def __init__(self, deltas: list[str], fail_at: int | None = None):
        self.deltas = deltas
        self.fail_at = fail_at
        self.messages: list[dict] | None = None

    def stream(self, messages: list[dict[str, str]]) -> Iterator[str]:
        self.messages = messages
        for i, d in enumerate(self.deltas):
            if self.fail_at is not None and i == self.fail_at:
                raise LLMError("busy")
            yield d


class ExplodingLLM:
    def stream(self, messages):
        raise AssertionError("LLM must not be called")


def _types(events):
    return [e["type"] for e in events]


def test_stream_emits_citations_then_tokens_then_cited_then_done():
    events = list(answer_stream("q", None, FakeIndex([_hit(0), _hit(1)]), FakeLLM(["Use ", "X [1]."]), k=4))
    assert _types(events) == ["citations", "token", "token", "cited", "done"]
    items = events[0]["items"]
    assert [it["n"] for it in items] == [1, 2]
    assert items[0] == {
        "n": 1,
        "source": "docs/en/docs/p0.md",
        "anchor": "a0",
        "snippet": "body text",
        "url": "https://x/p0/#a0",
    }
    assert events[3]["ns"] == [1]


def test_citation_snippet_is_truncated_to_200_chars():
    events = list(answer_stream("q", None, FakeIndex([_hit(0, "y" * 500)]), FakeLLM(["ok [1]"]), k=4))
    assert len(events[0]["items"][0]["snippet"]) == 200


def test_cited_event_drops_out_of_range_numbers():
    events = list(answer_stream("q", None, FakeIndex([_hit(0), _hit(1)]), FakeLLM(["a [1] b [9]"]), k=4))
    assert next(e for e in events if e["type"] == "cited")["ns"] == [1]


def test_search_receives_question_k_and_project():
    index = FakeIndex([_hit(0)])
    list(answer_stream("q?", "fastapi", index, FakeLLM(["ok"]), k=3))
    assert index.calls == [("q?", 3, "fastapi")]


def test_zero_hits_abstains_without_calling_llm():
    events = list(answer_stream("q", None, FakeIndex([]), ExplodingLLM(), k=4))
    assert events == [
        {"type": "citations", "items": []},
        {"type": "token", "text": ABSTAIN_TEXT},
        {"type": "cited", "ns": []},
        {"type": "done"},
    ]


def test_hits_dropped_by_context_budget_are_not_cited_or_sent():
    big = "z" * 8000  # ~2,000 tokens each; only the first fits the 2,400 budget
    llm = FakeLLM(["see [1] and [2]"])
    events = list(answer_stream("q", None, FakeIndex([_hit(0, big), _hit(1, big)]), llm, k=4))
    assert [it["n"] for it in events[0]["items"]] == [1]
    assert next(e for e in events if e["type"] == "cited")["ns"] == [1]
    assert "[2]" not in llm.messages[1]["content"]


def test_llm_error_emits_error_event_and_stops():
    events = list(answer_stream("q", None, FakeIndex([_hit(0)]), FakeLLM(["a"], fail_at=0), k=4))
    assert _types(events) == ["citations", "error"]
    assert events[-1]["message"] == "busy"


def test_llm_error_midstream_keeps_prior_tokens_then_error():
    events = list(answer_stream("q", None, FakeIndex([_hit(0)]), FakeLLM(["a", "b", "c"], fail_at=2), k=4))
    assert _types(events) == ["citations", "token", "token", "error"]


def test_empty_llm_answer_becomes_error_event():
    events = list(answer_stream("q", None, FakeIndex([_hit(0)]), FakeLLM([]), k=4))
    assert _types(events) == ["citations", "error"]
    assert events[-1]["message"] == EMPTY_ANSWER_MESSAGE
