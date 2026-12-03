"""Embedding cache: a sqlite file keyed by sha256(model + NUL + text), so ablation reruns
and later bake-offs embed each text once. Lives in `.cache/` (git-ignored), never in git."""

from __future__ import annotations

import hashlib
import sqlite3
from collections.abc import Callable
from pathlib import Path

import numpy as np

DEFAULT_PATH = Path(".cache/embeddings.sqlite")
BATCH = 64


class EmbeddingCache:
    def __init__(self, path: Path = DEFAULT_PATH, model: str = "") -> None:
        if not model:
            raise ValueError("the cache key needs a model name")
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(str(path))
        self._db.execute("CREATE TABLE IF NOT EXISTS vectors (key TEXT PRIMARY KEY, vec BLOB NOT NULL)")
        self._model = model

    def _key(self, text: str) -> str:
        return hashlib.sha256(f"{self._model}\0{text}".encode("utf-8")).hexdigest()

    def __len__(self) -> int:
        return self._db.execute("SELECT COUNT(*) FROM vectors").fetchone()[0]

    def _lookup(self, keys: list[str]) -> dict[str, np.ndarray]:
        found: dict[str, np.ndarray] = {}
        for i in range(0, len(keys), 500):
            part = keys[i : i + 500]
            rows = self._db.execute(f"SELECT key, vec FROM vectors WHERE key IN ({','.join('?' * len(part))})", part)
            found.update((k, np.frombuffer(v, dtype=np.float32)) for k, v in rows)
        return found

    def embed(self, texts: list[str], embed_fn: Callable[[list[str]], np.ndarray]) -> np.ndarray:
        """One float32 row per text; only texts missing from the cache reach `embed_fn`."""
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        keys = [self._key(t) for t in texts]
        found = self._lookup(sorted(set(keys)))
        missing = list(dict.fromkeys((k, t) for k, t in zip(keys, texts) if k not in found))
        for i in range(0, len(missing), BATCH):
            batch = missing[i : i + BATCH]
            rows = np.asarray(embed_fn([t for _, t in batch]), dtype=np.float32)
            if rows.shape[0] != len(batch):
                raise ValueError(f"embed_fn returned {rows.shape[0]} rows for {len(batch)} texts")
            with self._db:
                self._db.executemany("INSERT OR REPLACE INTO vectors VALUES (?, ?)", [(k, r.tobytes()) for (k, _), r in zip(batch, rows)])
            found.update((k, r.copy()) for (k, _), r in zip(batch, rows))
        return np.stack([found[k] for k in keys])

    def close(self) -> None:
        self._db.close()
