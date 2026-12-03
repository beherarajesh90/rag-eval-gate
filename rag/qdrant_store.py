"""Qdrant as the vector store (D17).

The same qdrant-client code runs in-process (a local folder or ":memory:", no server) and
against Qdrant Cloud or a Qdrant server; `Settings` picks which. Needs the `qdrant`
extra: pip install -c constraints.txt -e ".[qdrant]".
"""

from __future__ import annotations

from typing import Any
from urllib.parse import urlparse

from rag.config import Settings


def _client_class() -> Any:
    try:
        from qdrant_client import QdrantClient
    except ImportError as e:
        raise RuntimeError('qdrant-client is not installed: pip install -c constraints.txt -e ".[qdrant]"') from e
    return QdrantClient


def open_client(settings: Settings) -> Any:
    """Qdrant Cloud or a server when QDRANT_URL is set, else the local folder (or ":memory:").
    A local folder takes a single-process lock; a second opener gets qdrant-client's
    RuntimeError ("... already accessed by another instance of Qdrant client")."""
    client_class = _client_class()
    if settings.qdrant_url:
        return client_class(url=settings.qdrant_url, api_key=settings.qdrant_api_key or None)
    if settings.qdrant_path == ":memory:":
        return client_class(":memory:")
    return client_class(path=settings.qdrant_path)


def describe_target(settings: Settings) -> str:
    """Where the vectors live, for messages. Never includes the API key."""
    if settings.qdrant_url:
        return f"Qdrant at {urlparse(settings.qdrant_url).hostname or settings.qdrant_url}"
    return f"local {settings.qdrant_path}"
