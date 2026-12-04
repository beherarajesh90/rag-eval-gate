"""Embedding runtimes for the P1e bake-off (D17): fastembed on CPU, Ollama on the laptop
GPU, and OpenAI-compatible HTTP endpoints (OpenRouter free, OpenAI paid reference).

Every dense adapter returns L2-normalized float32 rows and adds the model's own query and
document prefixes itself, so a runtime never adds a second one. Hosted keys come only from
the environment; they never appear in `repr`, errors or results.
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable
from typing import Any

import numpy as np

HTTP_BATCH = 32
LOCAL_BATCH = 16  # fastembed defaults to 256 texts per batch; a 0.6B model then exhausts RAM
RETRIES = 5


class EmbedderUnavailable(Exception):
    """The runtime or model cannot be used here (server down, model not pulled, no key)."""


def _normalize(rows: Any) -> np.ndarray:
    rows = np.atleast_2d(np.asarray(rows, dtype=np.float32))
    norms = np.linalg.norm(rows, axis=1, keepdims=True)
    return np.divide(rows, norms, out=np.zeros_like(rows), where=norms > 0)


class FastembedDense:
    def __init__(self, model_id: str, *, query_prefix: str = "", doc_prefix: str = "", threads: int | None = 1, cache_dir: str | None = None, model: Any = None) -> None:
        if model is None:
            import fastembed

            model = fastembed.TextEmbedding(model_id, cache_dir=cache_dir, threads=threads)
        self._model, self._q, self._d = model, query_prefix, doc_prefix

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return _normalize(np.array(list(self._model.embed([self._d + t for t in texts], batch_size=LOCAL_BATCH))))

    def embed_query(self, text: str) -> np.ndarray:
        return _normalize(np.array(list(self._model.embed([self._q + text], batch_size=LOCAL_BATCH))))[0]


class FastembedSparse:
    def __init__(self, model_id: str, *, cache_dir: str | None = None, threads: int | None = 1, model: Any = None) -> None:
        if model is None:
            import fastembed

            model = fastembed.SparseTextEmbedding(model_id, cache_dir=cache_dir, threads=threads)
        self._model = model

    @staticmethod
    def _vector(e: Any) -> Any:
        from qdrant_client import models

        return models.SparseVector(indices=[int(i) for i in e.indices], values=[float(v) for v in e.values])

    def embed_documents(self, texts: list[str]) -> list[Any]:
        return [self._vector(e) for e in self._model.embed(list(texts), batch_size=LOCAL_BATCH)]

    def embed_query(self, text: str) -> Any:
        (e,) = list(self._model.query_embed([text]))
        return self._vector(e)


class OllamaDense:
    def __init__(self, model: str, *, query_prefix: str = "", doc_prefix: str = "", base_url: str = "http://localhost:11434", num_ctx: int = 2048, transport: Any = None) -> None:
        """`num_ctx` 2048: chunks are at most about 600 tokens, and Ollama's default context
        (32k for Qwen3) spills the model onto the CPU of a 6 GB GPU."""
        import httpx

        self._model, self._q, self._d, self._base, self._num_ctx = model, query_prefix, doc_prefix, base_url.rstrip("/"), num_ctx
        self._http = httpx.Client(base_url=self._base, timeout=300, transport=transport)

    def __repr__(self) -> str:
        return f"OllamaDense(model={self._model!r}, base_url={self._base!r})"

    def probe(self) -> dict[str, str]:
        import httpx

        try:
            version = self._http.get("/api/version").json()["version"]
            models = self._http.get("/api/tags").json().get("models", [])
        except httpx.HTTPError as e:
            raise EmbedderUnavailable(f"Ollama is not reachable at {self._base} ({type(e).__name__})") from None
        wanted = {self._model, f"{self._model}:latest"}
        for m in models:
            if m.get("name") in wanted or m.get("model") in wanted:
                return {"ollama": str(version), "digest": str(m.get("digest", ""))}
        raise EmbedderUnavailable(f"{self._model} is not pulled: run `ollama pull {self._model}`")

    def _embed(self, texts: list[str]) -> np.ndarray:
        rows = []
        for i in range(0, len(texts), HTTP_BATCH):
            r = self._http.post("/api/embed", json={"model": self._model, "input": texts[i : i + HTTP_BATCH], "options": {"num_ctx": self._num_ctx}})
            if r.status_code != 200:
                raise RuntimeError(f"ollama {self._model}: HTTP {r.status_code}")
            rows.extend(r.json()["embeddings"])
        return _normalize(rows)

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return self._embed([self._d + t for t in texts])

    def embed_query(self, text: str) -> np.ndarray:
        return self._embed([self._q + text])[0]

    def unload(self) -> None:
        """Free the GPU for the next candidate (`keep_alive: 0`)."""
        self._http.post("/api/embed", json={"model": self._model, "input": [], "keep_alive": 0})


class OpenAICompatDense:
    """`POST {base_url}/embeddings`; retries 429 and 5xx; refuses past `max_tokens` (chars / 4)."""

    def __init__(
        self,
        model: str,
        *,
        base_url: str,
        key_env: str,
        query_prefix: str = "",
        doc_prefix: str = "",
        transport: Any = None,
        sleep: Callable[[float], None] = time.sleep,
        max_tokens: int = 2_000_000,
    ) -> None:
        import httpx

        key = os.environ.get(key_env, "")
        if not key:
            raise EmbedderUnavailable(f"{key_env} is not set")
        self._model, self._base, self._q, self._d = model, base_url.rstrip("/"), query_prefix, doc_prefix
        self.__key = key
        self._sleep, self._max_tokens, self._used = sleep, max_tokens, 0
        self._http = httpx.Client(timeout=120, transport=transport)

    def __repr__(self) -> str:
        return f"OpenAICompatDense(model={self._model!r}, base_url={self._base!r})"

    def _post(self, batch: list[str]) -> list[list[float]]:
        status, reason = 0, ""
        for attempt in range(RETRIES):
            r = self._http.post(f"{self._base}/embeddings", json={"model": self._model, "input": batch}, headers={"Authorization": f"Bearer {self.__key}"})
            status = r.status_code
            if status == 200:
                data = sorted(r.json()["data"], key=lambda d: d["index"])
                return [d["embedding"] for d in data]
            reason = self._reason(r)
            if status != 429 and status < 500:
                break
            if attempt < RETRIES - 1:
                self._sleep(2.0 ** (attempt + 1))
        raise RuntimeError(f"{self._model}: HTTP {status}" + (f": {reason}" if reason else ""))

    def _reason(self, response: Any) -> str:
        """The provider's own error message (for example a content-screening refusal), short
        and with the key removed in case a provider echoes the request."""
        try:
            message = str(response.json().get("error", {}).get("message", ""))
        except Exception:
            return ""
        return message.replace(self.__key, "[key]")[:200]

    def _embed(self, texts: list[str]) -> np.ndarray:
        tokens = sum(len(t) for t in texts) // 4
        if self._used + tokens > self._max_tokens:
            raise RuntimeError(f"{self._model}: input would exceed the {self._max_tokens} token limit for this run")
        self._used += tokens
        rows: list[list[float]] = []
        for i in range(0, len(texts), HTTP_BATCH):
            rows.extend(self._post(texts[i : i + HTTP_BATCH]))
        return _normalize(rows)

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return self._embed([self._d + t for t in texts])

    def embed_query(self, text: str) -> np.ndarray:
        return self._embed([self._q + text])[0]


class FastembedColbert:
    """Late interaction (ColBERT): one float32 matrix of token vectors per text."""

    def __init__(self, model_id: str, *, threads: int | None = 1, cache_dir: str | None = None, model: Any = None) -> None:
        if model is None:
            import fastembed

            model = fastembed.LateInteractionTextEmbedding(model_id, cache_dir=cache_dir, threads=threads)
        self._model = model

    def embed_documents(self, texts: list[str]) -> list[np.ndarray]:
        return [np.asarray(e, dtype=np.float32) for e in self._model.embed(list(texts), batch_size=LOCAL_BATCH)]

    def embed_query(self, text: str) -> np.ndarray:
        (e,) = list(self._model.query_embed([text]))
        return np.asarray(e, dtype=np.float32)


class FastembedCrossEncoder:
    """Cross-encoder: one relevance score per (query, text) pair, in input order."""

    def __init__(self, model_id: str, *, threads: int | None = 1, cache_dir: str | None = None, model: Any = None) -> None:
        if model is None:
            from fastembed.rerank.cross_encoder import TextCrossEncoder

            model = TextCrossEncoder(model_id, cache_dir=cache_dir, threads=threads)
        self._model = model

    def score(self, query: str, texts: list[str]) -> list[float]:
        return [float(s) for s in self._model.rerank(query, list(texts))]
