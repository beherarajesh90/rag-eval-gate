"""The generator cache: a replay needs no key, and any change to what is sent is a miss."""

import pytest

from evals.judge.gemini import JudgeCache
from evals.smoke.generator import CachedGenerator
from rag.llm import LLMError

MSGS = [{"role": "system", "content": "s"}, {"role": "user", "content": "passage A"}]
PARAMS = {"model": "g", "temperature": 0}


class Live:
    calls = 0

    def stream(self, messages):
        self.calls += 1
        yield "an "
        yield "answer"


def _gen(tmp_path, live=None, params=PARAMS, max_calls=10):
    return CachedGenerator(live, params, JudgeCache(tmp_path / "g.jsonl"), max_calls=max_calls, sleep=lambda s: None)


def test_a_second_run_replays_from_the_file_without_a_live_client(tmp_path):
    live = Live()
    assert "".join(_gen(tmp_path, live).stream(MSGS)) == "an answer"
    replay = _gen(tmp_path, None)
    assert "".join(replay.stream(MSGS)) == "an answer" and replay.cache_hits == 1 and live.calls == 1


def test_changed_passages_or_parameters_miss(tmp_path):
    "".join(_gen(tmp_path, Live()).stream(MSGS))
    other = [MSGS[0], {"role": "user", "content": "passage B"}]
    with pytest.raises(LLMError):
        "".join(_gen(tmp_path, None).stream(other))
    with pytest.raises(LLMError):
        "".join(_gen(tmp_path, None, params={**PARAMS, "model": "h"}).stream(MSGS))


def test_the_live_call_cap_fails_closed_and_empty_answers_are_not_cached(tmp_path):
    with pytest.raises(LLMError):
        "".join(_gen(tmp_path, Live(), max_calls=0).stream(MSGS))

    class Empty:
        def stream(self, messages):
            yield " "

    "".join(_gen(tmp_path, Empty()).stream(MSGS))
    assert not (tmp_path / "g.jsonl").exists()


def test_the_default_pacing_stays_under_the_free_tier_token_limit(tmp_path):
    waits = []
    gen = CachedGenerator(Live(), PARAMS, JudgeCache(tmp_path / "g.jsonl"), max_calls=10, sleep=waits.append)
    for text in ("one", "two"):
        "".join(gen.stream([{"role": "user", "content": text}]))
    # 8,000 tokens a minute; a request averaged 1,316 tokens when measured, with the dense retriever
    assert len(waits) == 1 and 60 / waits[0] * 1316 < 8000
