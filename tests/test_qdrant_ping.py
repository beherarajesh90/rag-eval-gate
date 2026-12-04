"""Daily keep-alive for the free Qdrant Cloud cluster (suspended after a week idle)."""

import pytest

import rag.qdrant_ping as ping
from rag.config import Settings
from test_hybrid import CHUNKS, TOPIC_AXIS, _axis

import numpy as np


@pytest.fixture
def local_client(tmp_path):
    from rag.qdrant_store import QdrantIndex, open_client

    client = open_client(Settings(qdrant_path=str(tmp_path / "q")))
    QdrantIndex.build(client, CHUNKS, np.stack([_axis(TOPIC_AXIS[c.id]) for c in CHUNKS]))
    yield client
    client.close()


def test_ping_counts_the_served_collection(local_client, capsys):
    settings = Settings(qdrant_url="https://abc.cloud.qdrant.io:6333", qdrant_api_key="SECRET")
    assert ping.main(settings=settings, client=local_client, chunks=CHUNKS) == 0
    out = capsys.readouterr().out
    assert "3 points" in out and "abc.cloud.qdrant.io" in out and "SECRET" not in out


def test_ping_fails_without_url(capsys):
    assert ping.main(settings=Settings(), chunks=CHUNKS) == 1
    assert "QDRANT_URL is not set" in capsys.readouterr().err


def test_ping_failure_names_the_host_not_the_key(capsys):
    class Broken:
        def count(self, *a, **kw):
            raise ConnectionError("refused, api-key SECRET")

    settings = Settings(qdrant_url="https://abc.cloud.qdrant.io:6333", qdrant_api_key="SECRET")
    assert ping.main(settings=settings, client=Broken(), chunks=CHUNKS) == 1
    err = capsys.readouterr().err
    assert "abc.cloud.qdrant.io" in err and "SECRET" not in err
