"""One source for what the generator is sent: the client and the cache key read the same dict."""

from evals.smoke.run import smoke_settings
from rag.config import Settings
from rag.llm import GroqClient, generation_params


class Sdk:
    def __init__(self):
        self.sent = {}
        self.chat = self
        self.completions = self

    def create(self, **kwargs):
        self.sent = kwargs
        return []


def test_the_client_sends_exactly_the_parameters_the_cache_is_keyed_on():
    sdk = Sdk()
    list(GroqClient("k", "m", client=sdk).stream([{"role": "user", "content": "q"}]))
    sent = {k: v for k, v in sdk.sent.items() if k not in ("messages", "stream")}
    assert sent == generation_params("m")


def test_changing_a_client_setting_changes_the_parameters():
    assert generation_params("m") != generation_params("m", max_completion_tokens=2048)
    assert generation_params("m") != generation_params("m", reasoning_effort="medium")


def test_the_gate_takes_generator_settings_from_code_not_from_the_environment(monkeypatch):
    monkeypatch.setenv("GENERATOR_MODEL", "something-else")
    monkeypatch.setenv("TOP_K", "1")
    monkeypatch.setenv("MODEL_CACHE_DIR", "elsewhere")
    s = smoke_settings()
    assert s.generator_model == Settings().generator_model and s.top_k == Settings().top_k
    assert s.model_cache_dir == "elsewhere"
