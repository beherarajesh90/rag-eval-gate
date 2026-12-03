"""Qdrant store: client factory, QdrantIndex, fusion. In-process only (no server, no key)."""

import pytest

import rag.qdrant_store as qs
from rag.config import Settings


def test_open_client_with_url_passes_url_and_key(monkeypatch):
    calls = []
    monkeypatch.setattr(qs, "_client_class", lambda: (lambda *a, **kw: calls.append((a, kw)) or "client"))
    assert qs.open_client(Settings(qdrant_url="https://abc.cloud.qdrant.io:6333", qdrant_api_key="secret")) == "client"
    assert calls == [((), {"url": "https://abc.cloud.qdrant.io:6333", "api_key": "secret"})]


def test_open_client_local_path_and_memory(tmp_path):
    local = qs.open_client(Settings(qdrant_path=str(tmp_path / "q")))
    try:
        assert local.get_collections().collections == []
    finally:
        local.close()
    mem = qs.open_client(Settings(qdrant_path=":memory:"))
    assert mem.get_collections().collections == []


def test_second_local_client_is_refused(tmp_path):
    first = qs.open_client(Settings(qdrant_path=str(tmp_path / "q")))
    try:
        with pytest.raises(RuntimeError, match="already accessed"):
            qs.open_client(Settings(qdrant_path=str(tmp_path / "q")))
    finally:
        first.close()


def test_describe_target_never_shows_the_key():
    text = qs.describe_target(Settings(qdrant_url="https://abc.cloud.qdrant.io:6333", qdrant_api_key="secret"))
    assert "abc.cloud.qdrant.io" in text and "secret" not in text
    assert qs.describe_target(Settings(qdrant_path="store")) == "local store"


def test_missing_package_message(monkeypatch):
    import builtins

    real = builtins.__import__

    def fake(name, *a, **kw):
        if name.startswith("qdrant_client"):
            raise ImportError(name)
        return real(name, *a, **kw)

    monkeypatch.setattr(builtins, "__import__", fake)
    with pytest.raises(RuntimeError, match=r"\[qdrant\]"):
        qs._client_class()
