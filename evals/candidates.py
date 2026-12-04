"""Bake-off candidates (D17, spec "Embedding candidates") and their cached embeddings.

Tier is the serving cost order the selection rule uses: 0 local CPU, 1 local GPU, 2 free
hosted, 3 paid. Prefixes come from each model's card; adapters add them, never the runtime.
The cache key is "<runtime>:<model_id>:<role>", so the same model in two runtimes (Qwen3
0.6B in fastembed and Ollama) and its document and query roles never share rows.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from evals.embed_cache import EmbeddingCache
from rag.embed import QUERY_INSTRUCTION
from rag.hybrid import PARITY_MIN

QWEN_QUERY = "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: "
HOSTED = {
    "openrouter": ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY"),
    "openai": ("https://api.openai.com/v1", "OPENAI_API_KEY"),
}


class CandidateFailed(Exception):
    """The candidate ran but cannot be scored (wrong dimension, parity failure)."""


@dataclass(frozen=True)
class DenseCandidate:
    name: str
    runtime: str  # fastembed | ollama | openrouter | openai
    model_id: str
    dim: int
    tier: int
    size_gb: float
    query_prefix: str = ""
    doc_prefix: str = ""

    def cache_key(self, role: str) -> str:
        return f"{self.runtime}:{self.model_id}:{role}"

    def embedder(self, *, threads: int | None = 1, cache_dir: str | None = None, transport: Any = None) -> Any:
        from evals.embedders import FastembedDense, OllamaDense, OpenAICompatDense

        prefixes = {"query_prefix": self.query_prefix, "doc_prefix": self.doc_prefix}
        if self.runtime == "fastembed":
            return FastembedDense(self.model_id, threads=threads, cache_dir=cache_dir, **prefixes)
        if self.runtime == "ollama":
            return OllamaDense(self.model_id, transport=transport, **prefixes)
        base_url, key_env = HOSTED[self.runtime]
        return OpenAICompatDense(self.model_id, base_url=base_url, key_env=key_env, transport=transport, **prefixes)


@dataclass(frozen=True)
class SparseCandidate:
    name: str
    model_id: str  # "bm25s" means the existing BM25Index
    idf: bool
    size_gb: float

    def embedder(self, *, threads: int | None = 1, cache_dir: str | None = None) -> Any:
        from evals.embedders import FastembedSparse

        return FastembedSparse(self.model_id, threads=threads, cache_dir=cache_dir)


DENSE: tuple[DenseCandidate, ...] = (
    DenseCandidate("bge-small", "fastembed", "BAAI/bge-small-en-v1.5", 384, 0, 0.067, QUERY_INSTRUCTION),
    DenseCandidate("granite-small-r2", "fastembed", "ibm-granite/granite-embedding-small-english-r2", 384, 0, 0.18),
    DenseCandidate("nomic-v1.5", "fastembed", "nomic-ai/nomic-embed-text-v1.5", 768, 0, 0.52, "search_query: ", "search_document: "),
    DenseCandidate("qwen3-0.6b", "fastembed", "Qwen/Qwen3-Embedding-0.6B", 1024, 0, 2.38, QWEN_QUERY),
    DenseCandidate("qwen3-0.6b-ollama", "ollama", "qwen3-embedding:0.6b", 1024, 1, 0.64, QWEN_QUERY),
    DenseCandidate("embeddinggemma", "ollama", "embeddinggemma", 768, 1, 0.62, "task: search result | query: ", "title: none | text: "),
    DenseCandidate("qwen3-4b", "ollama", "qwen3-embedding:4b", 2560, 1, 2.5, QWEN_QUERY),
    DenseCandidate("nemotron-1b", "openrouter", "nvidia/nemotron-3.5-embed-1b:free", 2048, 2, 0.0),
    DenseCandidate("openai-3-small", "openai", "text-embedding-3-small", 1536, 3, 0.0),
)

SPARSE: tuple[SparseCandidate, ...] = (
    SparseCandidate("bm25s", "bm25s", False, 0.0),
    SparseCandidate("qdrant-bm25", "Qdrant/bm25", True, 0.01),
    SparseCandidate("splade-pp", "prithivida/Splade_PP_en_v1", False, 0.53),
    SparseCandidate("minicoil", "Qdrant/minicoil-v1", True, 0.09),
)



@dataclass(frozen=True)
class RerankCandidate:
    name: str
    model_id: str
    kind: str  # colbert | cross-encoder
    size_gb: float

    def embedder(self, *, threads: int | None = 1, cache_dir: str | None = None) -> Any:
        from evals.embedders import FastembedColbert, FastembedCrossEncoder

        cls = FastembedColbert if self.kind == "colbert" else FastembedCrossEncoder
        return cls(self.model_id, threads=threads, cache_dir=cache_dir)


RERANKERS: tuple[RerankCandidate, ...] = (
    RerankCandidate("colbert", "answerdotai/answerai-colbert-small-v1", "colbert", 0.13),
    RerankCandidate("cross-encoder", "BAAI/bge-reranker-v2-m3-int8", "cross-encoder", 0.57),
)


def embed_cached(candidate: DenseCandidate, embedder: Any, texts: list[str], role: str, cache_path: Path) -> np.ndarray:
    """Rows for `texts` in `role` ("doc" or "query"); only uncached texts reach the model.
    A wrong dimension fails before anything is cached."""
    if role not in ("doc", "query"):
        raise ValueError(f"role must be doc or query, not {role!r}")

    def embed(batch: list[str]) -> np.ndarray:
        rows = embedder.embed_documents(batch) if role == "doc" else np.stack([embedder.embed_query(t) for t in batch])
        rows = np.asarray(rows, dtype=np.float32)
        if rows.ndim != 2 or rows.shape[1] != candidate.dim:
            raise CandidateFailed(f"{candidate.name}: expected dimension {candidate.dim}, got {rows.shape[-1]}")
        return rows

    cache = EmbeddingCache(Path(cache_path), candidate.cache_key(role))
    try:
        return cache.embed(list(texts), embed)
    finally:
        cache.close()


def check_parity(candidate: DenseCandidate, embedder: Any, text: str, cached: np.ndarray, role: str = "doc") -> float:
    """Re-embed one text without the cache; it must match the cached row (spec: parity
    carries over to every runtime). The runner checks a document and a query: after a
    re-chunk the document may be a fresh cache miss, while the query row is still old."""
    fresh = np.asarray(embedder.embed_documents([text]) if role == "doc" else [embedder.embed_query(text)], dtype=np.float32)[0]
    cosine = float(np.dot(fresh, np.asarray(cached, dtype=np.float32)))
    if cosine < PARITY_MIN:
        raise CandidateFailed(f"{candidate.name}: {role} parity {cosine:.3f} < {PARITY_MIN} (cached vectors differ from the model; delete every cache row whose key starts with {candidate.runtime}:{candidate.model_id}:)")
    return cosine


def describe(candidate: DenseCandidate, embedder: Any) -> dict[str, str]:
    """Runtime and version recorded beside every result row."""
    out = {"runtime": candidate.runtime, "model_id": candidate.model_id, "dim": str(candidate.dim)}
    if candidate.runtime == "fastembed":
        import fastembed

        out["version"] = f"fastembed {fastembed.__version__}"
    elif candidate.runtime == "ollama":
        info = embedder.probe()
        out["version"] = f"ollama {info['ollama']}, digest {info['digest']}"
    else:
        out["version"] = "hosted"
    return out
