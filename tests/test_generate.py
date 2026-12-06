from rag.generate import ABSTAIN_TEXT, build_messages, extract_citations, fit_context
from rag.types import Chunk, Hit


def _hit(i: int, text: str = "body") -> Hit:
    c = Chunk(f"c{i}", "fastapi", f"docs/en/docs/p{i}.md", (f"H{i}",), f"a{i}", f"https://x/p{i}/#a{i}", text)
    return Hit(chunk=c, score=10.0 - i, rank=i + 1)


def test_build_messages_numbers_context_and_includes_rules():
    msgs = build_messages("How?", [_hit(0, "alpha"), _hit(1, "beta")])
    system, user = msgs[0], msgs[1]
    assert system["role"] == "system" and user["role"] == "user"
    assert ABSTAIN_TEXT in system["content"]
    assert "[1]" in user["content"] and "[2]" in user["content"]
    assert user["content"].index("alpha") < user["content"].index("beta")
    assert "docs/en/docs/p0.md#a0" in user["content"]


def test_build_messages_keeps_question_out_of_system_message():
    msgs = build_messages("UNIQUE_QUESTION_TEXT", [_hit(0)])
    assert "UNIQUE_QUESTION_TEXT" not in msgs[0]["content"]
    assert "UNIQUE_QUESTION_TEXT" in msgs[1]["content"]


def test_fit_context_keeps_top_ranked_hits_within_token_budget():
    hits = [_hit(i, "x" * 800) for i in range(5)]  # ~200 approx tokens each
    kept = fit_context(hits, max_tokens=650)
    assert [h.chunk.id for h in kept] == ["c0", "c1", "c2"]


def test_fit_context_returns_all_when_under_budget_and_empty_for_none():
    hits = [_hit(i, "short") for i in range(3)]
    assert fit_context(hits, max_tokens=2400) == hits
    assert fit_context([], max_tokens=2400) == []


def test_extract_citations_returns_sorted_unique_in_range():
    assert extract_citations("a [2] b [1][2] c", n_hits=3) == [1, 2]


def test_extract_citations_accepts_fullwidth_brackets_used_by_gpt_oss():
    assert extract_citations("Use it 【2】 and 【1†L3-L5】.", n_hits=3) == [1, 2]


def test_extract_citations_ignores_non_numeric_brackets():
    assert extract_citations('allow_origins=["*"] see [1]', n_hits=3) == [1]


def test_system_prompt_asks_for_ascii_square_brackets():
    msgs = build_messages("q", [_hit(0)])
    assert "ASCII square brackets" in msgs[0]["content"]


def test_extract_citations_drops_out_of_range_and_handles_none():
    assert extract_citations("x [9] [0]", n_hits=3) == []
    assert extract_citations("no cites", n_hits=3) == []
    assert extract_citations("see [1, 3]", n_hits=3) == [1, 3]


def test_extract_citations_skips_code_samples():
    """Index expressions in code (`tasks[2]`, `x[1]`) are not citations; only prose counts."""
    answer = "Use it like `items[2]` [1].\n```python\ntasks[3] = 0\nx[1]\n```\nSee also [2]."
    assert extract_citations(answer, n_hits=4) == [1, 2]
