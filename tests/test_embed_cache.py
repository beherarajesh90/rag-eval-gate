"""sqlite embedding cache: each (model, text) is embedded once."""

import numpy as np

from evals.embed_cache import EmbeddingCache


def counting():
    seen: list[str] = []

    def embed(texts):
        seen.extend(texts)
        return np.array([[len(t), 1.0, 0.5] for t in texts], dtype=np.float32)

    return embed, seen


def test_embeds_each_text_once_across_calls(tmp_path):
    embed, seen = counting()
    cache = EmbeddingCache(tmp_path / "e.sqlite", "m")
    first = cache.embed(["a", "bb", "a"], embed)
    second = cache.embed(["bb", "ccc"], embed)
    assert seen == ["a", "bb", "ccc"]
    assert first.shape == (3, 3) and first.dtype == np.float32
    assert np.array_equal(first[1], second[0]) and np.array_equal(first[0], first[2])
    assert len(cache) == 3


def test_key_includes_model_and_survives_reopen(tmp_path):
    embed, seen = counting()
    EmbeddingCache(tmp_path / "e.sqlite", "m1").embed(["a"], embed)
    EmbeddingCache(tmp_path / "e.sqlite", "m2").embed(["a"], embed)
    EmbeddingCache(tmp_path / "e.sqlite", "m1").embed(["a"], embed)
    assert seen == ["a", "a"]


def test_batches_of_64(tmp_path):
    sizes: list[int] = []

    def embed(texts):
        sizes.append(len(texts))
        return np.ones((len(texts), 2), dtype=np.float32)

    EmbeddingCache(tmp_path / "e.sqlite", "m").embed([str(i) for i in range(130)], embed)
    assert sizes == [64, 64, 2]


def test_empty_input(tmp_path):
    assert EmbeddingCache(tmp_path / "e.sqlite", "m").embed([], lambda t: 1 / 0).shape[0] == 0
