from types import SimpleNamespace

import pytest

from rag.llm import GroqClient, LLMError

KEY = "gsk_secret_key_123"


def _chunk(content=None, reasoning=None):
    delta = SimpleNamespace(content=content, reasoning=reasoning)
    return SimpleNamespace(choices=[SimpleNamespace(delta=delta)])


class FakeCompletions:
    def __init__(self, chunks=None, error: Exception | None = None, error_after: int | None = None):
        self.chunks = chunks or []
        self.error = error
        self.error_after = error_after
        self.kwargs: dict = {}

    def create(self, **kwargs):
        self.kwargs = kwargs
        if self.error is not None and self.error_after is None:
            raise self.error

        def gen():
            for i, c in enumerate(self.chunks):
                if self.error_after is not None and i == self.error_after:
                    raise self.error
                yield c

        return gen()


def _client(completions: FakeCompletions) -> GroqClient:
    fake_sdk = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    return GroqClient(api_key=KEY, model="openai/gpt-oss-120b", client=fake_sdk)


def test_groq_client_streams_only_answer_content():
    comp = FakeCompletions([_chunk(reasoning="thinking..."), _chunk(content="Hello"), _chunk(content=" world"), _chunk()])
    out = list(_client(comp).stream([{"role": "user", "content": "q"}]))
    assert out == ["Hello", " world"]


def test_groq_client_reasoning_only_delta_yields_nothing():
    comp = FakeCompletions([_chunk(reasoning="r1"), _chunk(reasoning="r2")])
    assert list(_client(comp).stream([{"role": "user", "content": "q"}])) == []


def test_groq_client_sends_low_reasoning_and_completion_cap():
    comp = FakeCompletions([_chunk(content="x")])
    list(_client(comp).stream([{"role": "user", "content": "q"}]))
    kw = comp.kwargs
    assert kw["model"] == "openai/gpt-oss-120b"
    assert kw["stream"] is True
    assert kw["reasoning_effort"] == "low"
    assert kw["include_reasoning"] is False
    assert kw["max_completion_tokens"] == 1024
    assert kw["temperature"] == 0
    assert "max_tokens" not in kw


def test_groq_client_wraps_provider_errors_in_llmerror():
    comp = FakeCompletions(error=RuntimeError(f"401 invalid key {KEY}"))
    with pytest.raises(LLMError) as exc:
        list(_client(comp).stream([{"role": "user", "content": "q"}]))
    assert KEY not in str(exc.value)


class ClosableStream:
    def __init__(self, chunks):
        self._chunks = chunks
        self.closed = False

    def __iter__(self):
        return iter(self._chunks)

    def close(self):
        self.closed = True


def test_groq_client_closes_upstream_stream_when_consumer_stops():
    stream = ClosableStream([_chunk(content="a"), _chunk(content="b")])
    comp = FakeCompletions()
    comp.create = lambda **kw: stream  # type: ignore[method-assign]
    gen = _client(comp).stream([{"role": "user", "content": "q"}])
    assert next(gen) == "a"
    gen.close()
    assert stream.closed


def test_groq_client_builds_sdk_with_no_retries_and_short_timeout(monkeypatch):
    import groq

    captured = {}

    class FakeGroq:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr(groq, "Groq", FakeGroq)
    GroqClient(api_key=KEY, model="m")
    assert captured["api_key"] == KEY
    assert captured["max_retries"] == 0
    assert captured["timeout"] == 30.0


def test_groq_client_temperature_is_configurable():
    comp = FakeCompletions([_chunk(content="x")])
    fake_sdk = SimpleNamespace(chat=SimpleNamespace(completions=comp))
    list(GroqClient(api_key=KEY, model="m", client=fake_sdk, temperature=0.6).stream([]))
    assert comp.kwargs["temperature"] == 0.6


def test_groq_client_logs_warning_when_answer_is_truncated(caplog):
    final = SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=None), finish_reason="length")])
    comp = FakeCompletions([_chunk(content="partial"), final])
    with caplog.at_level("WARNING", logger="rag.llm"):
        out = list(_client(comp).stream([{"role": "user", "content": "q"}]))
    assert out == ["partial"]
    assert any("finish_reason=length" in r.getMessage() for r in caplog.records)


def test_groq_client_does_not_warn_on_normal_stop(caplog):
    final = SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=None), finish_reason="stop")])
    with caplog.at_level("WARNING", logger="rag.llm"):
        list(_client(FakeCompletions([_chunk(content="ok"), final])).stream([]))
    assert not caplog.records


def test_groq_client_wraps_midstream_errors_in_llmerror():
    comp = FakeCompletions([_chunk(content="a"), _chunk(content="b")], error=RuntimeError("boom"), error_after=1)
    gen = _client(comp).stream([{"role": "user", "content": "q"}])
    assert next(gen) == "a"
    with pytest.raises(LLMError):
        next(gen)
