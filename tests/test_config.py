import pytest

from rag.config import Settings


def test_settings_from_env_reads_overrides_and_defaults():
    s = Settings.from_env(
        {
            "GROQ_API_KEY": "k",
            "GENERATOR_MODEL": "m",
            "ALLOWED_ORIGIN": "https://x.app",
        }
    )
    assert s.groq_api_key == "k"
    assert s.generator_model == "m"
    assert s.allowed_origin == "https://x.app"
    assert s.top_k == 4
    assert s.daily_cap == 30


def test_settings_from_empty_env_does_not_raise():
    s = Settings.from_env({})
    assert s.groq_api_key == ""
    assert s.chunks_path == "data/chunks.jsonl"
    assert s.index_dir == "index/bm25"


def test_settings_int_overrides_are_parsed():
    s = Settings.from_env({"TOP_K": "7", "DAILY_CAP": "5"})
    assert s.top_k == 7
    assert s.daily_cap == 5


def test_settings_blank_values_fall_back_to_defaults():
    s = Settings.from_env(
        {"GENERATOR_MODEL": "", "ALLOWED_ORIGIN": "  ", "TOP_K": "", "DAILY_CAP": " "}
    )
    d = Settings()
    assert s.generator_model == d.generator_model
    assert s.allowed_origin == d.allowed_origin
    assert s.top_k == d.top_k
    assert s.daily_cap == d.daily_cap


def test_allowed_origins_splits_list_and_strips_slashes_and_spaces():
    s = Settings.from_env({"ALLOWED_ORIGIN": "https://a.vercel.app/, http://localhost:3000 ,,"})
    assert s.allowed_origins == ("https://a.vercel.app", "http://localhost:3000")


def test_require_llm_key_returns_key_when_present():
    assert Settings.from_env({"GROQ_API_KEY": "k"}).require_llm_key() == "k"


def test_require_llm_key_raises_when_missing():
    with pytest.raises(ValueError, match="GROQ_API_KEY"):
        Settings.from_env({}).require_llm_key()


def test_trusted_proxy_hops_defaults_to_zero_and_reads_env():
    assert Settings.from_env({}).trusted_proxy_hops == 0
    assert Settings.from_env({"TRUSTED_PROXY_HOPS": "2"}).trusted_proxy_hops == 2


def test_settings_repr_never_shows_the_api_key():
    assert "k-secret" not in repr(Settings(groq_api_key="k-secret"))


def test_per_ip_per_day_defaults_to_ten_and_reads_env():
    assert Settings.from_env({}).per_ip_per_day == 10
    assert Settings.from_env({"PER_IP_PER_DAY": "3"}).per_ip_per_day == 3


def test_qdrant_settings_from_env_and_key_hidden():
    s = Settings.from_env({"QDRANT_URL": "https://abc.cloud.qdrant.io:6333", "QDRANT_API_KEY": "secret", "QDRANT_PATH": "x"})
    assert (s.qdrant_url, s.qdrant_api_key, s.qdrant_path) == ("https://abc.cloud.qdrant.io:6333", "secret", "x")
    assert "secret" not in repr(s)
    assert Settings.from_env({}).qdrant_path == ".qdrant" and Settings().qdrant_url == ""


def test_retrieval_mode_is_validated():
    assert Settings.from_env({"RETRIEVAL": "Dense"}).retrieval == "dense"
    with pytest.raises(ValueError, match="RETRIEVAL"):
        Settings.from_env({"RETRIEVAL": "nonsense"})


def test_qdrant_path_explicit_only_when_set():
    assert Settings.from_env({}).qdrant_path_explicit is False
    assert Settings.from_env({"QDRANT_PATH": "/tmp/q"}).qdrant_path_explicit is True


def test_qdrant_timeout_default_and_env():
    assert Settings.from_env({}).qdrant_timeout == 5
    assert Settings.from_env({"QDRANT_TIMEOUT": "9"}).qdrant_timeout == 9
