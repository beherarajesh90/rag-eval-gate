"""Runtime settings, read from environment variables.

Importing this module has no side effects. `Settings.from_env` never raises, so
tools that do not call an LLM (index building, tests) run with an empty
environment. Only `require_llm_key` enforces that the Groq key is present.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, field


# When BM25 finds nothing, dense results count only if the top cosine reaches this (see Settings).
MIN_DENSE_SCORE = 0.64

RETRIEVAL_MODES = ("bm25", "hybrid", "dense")

@dataclass(frozen=True)
class Settings:
    groq_api_key: str = field(default="", repr=False)  # never shown in logs or tracebacks
    generator_model: str = "openai/gpt-oss-120b"
    top_k: int = 4
    max_question_chars: int = 500
    daily_cap: int = 30
    per_ip_per_minute: int = 2
    # Per-client share of the day, so one visitor cannot use up the global daily cap.
    per_ip_per_day: int = 10
    # Thumbs feedback has its own limits, so ratings never use the answer quota.
    feedback_per_minute: int = 10
    feedback_per_ip_per_day: int = 20
    feedback_daily_cap: int = 200
    # Ingestion Lab (P1b): uploads are tight; chunk and search calls follow every parameter change.
    lab_uploads_per_minute: int = 5
    lab_uploads_per_day: int = 50
    lab_calls_per_minute: int = 60
    lab_urls_per_day: int = 200
    # Proxies that append to X-Forwarded-For after the real client (Render: 2). 0 = rightmost entry.
    trusted_proxy_hops: int = 0
    allowed_origin: str = "http://localhost:3000"
    # Sign-in (D27): off unless both the issuer and the audience are set.
    auth_issuer: str = ""
    auth_audience: str = ""
    auth_jwks_url: str = ""  # empty: the issuer's /.well-known/jwks.json
    auth_role_claim: str = "https://rag-eval-gate/roles"
    auth_staff_role: str = "staff"
    internal_dir: str = "data/internal"
    index_dir: str = "index/bm25"
    chunks_path: str = "data/chunks.jsonl"
    # "hybrid" (BM25 + dense with RRF), "dense" (dense alone, BM25 as the fallback) or "bm25".
    retrieval: str = "hybrid"
    dense_dir: str = "data/dense"
    model_cache_dir: str = "models"
    # When BM25 finds nothing, dense results are used only if the top cosine reaches this.
    # Spot check 2026-12-03 (bge-small, with the query instruction): nonsense tops out at
    # 0.617, real questions start at 0.663. Anecdotal; P1d measures it on the golden set.
    min_dense_score: float = MIN_DENSE_SCORE
    # Qdrant (P1e): QDRANT_URL set means Qdrant Cloud or a server; otherwise a local folder
    # (in-process, no server), or ":memory:".
    qdrant_url: str = ""
    qdrant_api_key: str = field(default="", repr=False)  # never shown in logs or tracebacks
    qdrant_path: str = ".qdrant"
    # True only when QDRANT_PATH came from the environment: the server never opens the default folder.
    qdrant_path_explicit: bool = False
    # Seconds for each call to a remote Qdrant, so a hung cluster falls back to BM25 in time.
    qdrant_timeout: int = 5

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> Settings:
        e = os.environ if env is None else env
        d = cls()

        def get(name: str, default: str) -> str:
            # Blank values (common with platform env UIs and .env templates) mean "unset".
            value = (e.get(name) or "").strip()
            return value or default

        retrieval = get("RETRIEVAL", d.retrieval).lower()
        if retrieval not in RETRIEVAL_MODES:
            raise ValueError(f"RETRIEVAL must be one of {RETRIEVAL_MODES}, not {retrieval!r}")
        return cls(
            groq_api_key=get("GROQ_API_KEY", d.groq_api_key),
            generator_model=get("GENERATOR_MODEL", d.generator_model),
            top_k=int(get("TOP_K", str(d.top_k))),
            max_question_chars=int(get("MAX_QUESTION_CHARS", str(d.max_question_chars))),
            daily_cap=int(get("DAILY_CAP", str(d.daily_cap))),
            per_ip_per_minute=int(get("PER_IP_PER_MINUTE", str(d.per_ip_per_minute))),
            per_ip_per_day=int(get("PER_IP_PER_DAY", str(d.per_ip_per_day))),
            feedback_per_minute=int(get("FEEDBACK_PER_MINUTE", str(d.feedback_per_minute))),
            feedback_per_ip_per_day=int(get("FEEDBACK_PER_IP_PER_DAY", str(d.feedback_per_ip_per_day))),
            feedback_daily_cap=int(get("FEEDBACK_DAILY_CAP", str(d.feedback_daily_cap))),
            lab_uploads_per_minute=int(get("LAB_UPLOADS_PER_MINUTE", str(d.lab_uploads_per_minute))),
            lab_uploads_per_day=int(get("LAB_UPLOADS_PER_DAY", str(d.lab_uploads_per_day))),
            lab_calls_per_minute=int(get("LAB_CALLS_PER_MINUTE", str(d.lab_calls_per_minute))),
            lab_urls_per_day=int(get("LAB_URLS_PER_DAY", str(d.lab_urls_per_day))),
            trusted_proxy_hops=int(get("TRUSTED_PROXY_HOPS", str(d.trusted_proxy_hops))),
            allowed_origin=get("ALLOWED_ORIGIN", d.allowed_origin),
            auth_issuer=get("AUTH_ISSUER", d.auth_issuer),
            auth_audience=get("AUTH_AUDIENCE", d.auth_audience),
            auth_jwks_url=get("AUTH_JWKS_URL", d.auth_jwks_url),
            auth_role_claim=get("AUTH_ROLE_CLAIM", d.auth_role_claim),
            auth_staff_role=get("AUTH_STAFF_ROLE", d.auth_staff_role),
            internal_dir=get("INTERNAL_DIR", d.internal_dir),
            index_dir=get("INDEX_DIR", d.index_dir),
            chunks_path=get("CHUNKS_PATH", d.chunks_path),
            retrieval=retrieval,
            dense_dir=get("DENSE_DIR", d.dense_dir),
            model_cache_dir=get("MODEL_CACHE_DIR", d.model_cache_dir),
            min_dense_score=float(get("MIN_DENSE_SCORE", str(d.min_dense_score))),
            qdrant_url=get("QDRANT_URL", d.qdrant_url),
            qdrant_api_key=get("QDRANT_API_KEY", d.qdrant_api_key),
            qdrant_path=get("QDRANT_PATH", d.qdrant_path),
            qdrant_path_explicit=bool((e.get("QDRANT_PATH") or "").strip()),
            qdrant_timeout=int(get("QDRANT_TIMEOUT", str(d.qdrant_timeout))),
        )

    @property
    def allowed_origins(self) -> tuple[str, ...]:
        """ALLOWED_ORIGIN as a comma-separated list. Browsers send Origin without a trailing
        slash, so trailing slashes and spaces are stripped to keep exact matching working."""
        return tuple(o.strip().rstrip("/") for o in self.allowed_origin.split(",") if o.strip().rstrip("/"))

    def require_llm_key(self) -> str:
        if not self.groq_api_key:
            raise ValueError("GROQ_API_KEY is not set")
        return self.groq_api_key
