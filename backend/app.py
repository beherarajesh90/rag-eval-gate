"""FastAPI service: GET /health, POST /query (Server-Sent Events), POST /feedback, /lab (backend/lab.py).

Run: uvicorn backend.app:build_app --factory --host 0.0.0.0 --port 7860
Importing this module has no side effects; `build_app` reads the environment.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import traceback
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Literal, Protocol

from datetime import UTC, datetime

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

from backend import observe
from backend.auth import PUBLIC, STAFF, AuthError, Verifier
from backend.body_limit import BodyLimit
from backend.feedback import AnswerLog, FeedbackStore, MemoryFeedbackStore
from backend.lab import GONE_MESSAGE, LabSessions, lab_router
from backend.limits import DailyCap, SlidingWindowLimiter
from rag.access import MemberRetriever, load_internal
from rag.config import Settings
from rag.generate import DOCS, DOCUMENT
from rag.llm import LLMClient
from rag.pipeline import answer_stream
from rag.redact import redact
from rag.types import Hit

log = logging.getLogger(__name__)

GENERIC_ERROR_MESSAGE = "Something went wrong while answering. Please try again."
QUOTA_REACHED = {"error": "quota_reached"}
RATE_LIMITED = {"error": "rate_limited"}
# The largest valid /query body is about 6 KB: 500 characters, each an escaped surrogate pair.
MAX_JSON_BYTES = 16 * 1024


class Index(Protocol):
    def __len__(self) -> int: ...
    def search(self, query: str, k: int, project: str | None = None) -> list[Hit]: ...


class QueryRequest(BaseModel):
    question: str
    project: Literal["fastapi"] | None = None
    document: str | None = Field(default=None, max_length=64)  # a Lab session: search only that upload


class FeedbackRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")  # an id and a rating only: no client text is stored

    answer_id: uuid.UUID
    rating: Literal["up", "down"]


def client_key(request: Request, trusted_proxy_hops: int = 0) -> str:
    """The X-Forwarded-For entry just left of the `trusted_proxy_hops` entries our own
    platform proxies append (entries further left are client-controlled), else the
    socket peer. A chain shorter than expected falls back to its rightmost entry."""
    # Join every header line: a client-sent extra line must not hide the appended chain.
    forwarded = ",".join(request.headers.getlist("x-forwarded-for"))
    parts = [p.strip() for p in forwarded.split(",") if p.strip()]
    if len(parts) > trusted_proxy_hops:
        return parts[len(parts) - 1 - trusted_proxy_hops]
    if parts:
        return parts[-1]  # shorter than expected: use the proxy-side end, never a left (client) value
    return request.client.host if request.client else "unknown"


def _sse(event: dict[str, Any]) -> str:
    return f"data: {json.dumps(event, ensure_ascii=False)}\n\n"


def create_app(settings: Settings, index: Index, llm: LLMClient, *, feedback_store: FeedbackStore | None = None,
               lab_sessions: LabSessions | None = None, tracer_provider: Any = None,
               verifier: Verifier | None = None, internal: Any = None) -> FastAPI:
    app = FastAPI(title="rag-eval-gate", docs_url=None, redoc_url=None, telemetry=observe.telemetry(tracer_provider))
    tracer = observe.tracer(tracer_provider)
    # Added before CORS, so CORS wraps it and the browser can read a refusal.
    app.add_middleware(BodyLimit, max_bytes=MAX_JSON_BYTES, paths=("/query", "/feedback", "/lab/documents/url"))
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings.allowed_origins),
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type", "Authorization"],
    )
    per_ip = SlidingWindowLimiter(settings.per_ip_per_minute, 60)
    feedback_per_ip = SlidingWindowLimiter(settings.feedback_per_minute, 60)
    feedback_per_ip_day = SlidingWindowLimiter(settings.feedback_per_ip_per_day, 24 * 60 * 60)
    feedback_daily = DailyCap(settings.feedback_daily_cap)
    answers = AnswerLog()
    store: FeedbackStore = feedback_store if feedback_store is not None else MemoryFeedbackStore()
    per_ip_day = SlidingWindowLimiter(settings.per_ip_per_day, 24 * 60 * 60)
    daily = DailyCap(settings.daily_cap)
    me_per_ip = SlidingWindowLimiter(settings.feedback_per_minute, 60)

    def _access(request: Request) -> str:
        """The caller's role. With sign-in off, everyone is public and any header is ignored."""
        return verifier.role(request.headers.get("authorization")) if verifier else PUBLIC

    @app.get("/me")
    def me(request: Request):
        if not me_per_ip.allow(client_key(request, settings.trusted_proxy_hops)):
            return JSONResponse(RATE_LIMITED, status_code=429, headers={"Retry-After": "60"})
        try:
            return {"role": _access(request)}
        except AuthError as e:
            return JSONResponse({"detail": str(e)}, status_code=e.status)

    lab_sessions = lab_sessions or LabSessions()
    app.include_router(lab_router(settings, lab_sessions, lambda r: client_key(r, settings.trusted_proxy_hops)))

    @app.get("/")
    def root() -> dict[str, str]:
        return {"service": "rag-eval-gate", "info": "RAG API over the FastAPI docs. POST /query, POST /feedback, GET /health, /lab/documents."}

    @app.get("/health")
    def health() -> dict[str, Any]:
        status = getattr(index, "status", None)
        return {"status": "ok", "chunks": len(index), **(status() if callable(status) else {})}

    @app.post("/query")
    def query(body: QueryRequest, request: Request):
        question = body.question.strip()
        if not question or len(body.question) > settings.max_question_chars:
            raise HTTPException(422, f"question must be 1 to {settings.max_question_chars} characters")
        key = client_key(request, settings.trusted_proxy_hops)
        if not per_ip.allow(key):
            observe.rejected("rate_limited")
            return JSONResponse(RATE_LIMITED, status_code=429, headers={"Retry-After": "60"})
        try:  # after the per-minute limit, so guessing tokens is limited too
            access = _access(request)
        except AuthError as e:
            observe.rejected("unauthorized" if e.status == 401 else "auth_unavailable")
            return JSONResponse({"detail": str(e)}, status_code=e.status)
        if body.document is not None:  # looked up first: a forgotten document costs no quota
            retriever = lab_sessions.retriever(body.document)
            if retriever is None:
                observe.rejected("document_gone")
                return JSONResponse({"detail": GONE_MESSAGE}, status_code=404)
            source, mode, style = "upload", retriever.mode, DOCUMENT
        else:
            retriever = MemberRetriever(index, internal) if access == STAFF and internal is not None else index
            source, mode, style = "docs", _retrieval_mode(index), DOCS
        if not per_ip_day.allow(key) or not daily.take():
            observe.rejected("quota_reached")
            return JSONResponse(QUOTA_REACHED, status_code=429)
        record = observe.QueryRecord(tracer, settings.generator_model, mode, access, source)

        def events() -> Iterator[str]:
            sections: dict[int, str] = {}
            parts: list[str] = []
            cited: list[int] = []
            try:
                metered = observe.Metered(llm, record)
                for event in answer_stream(question, body.project, retriever, metered, settings.top_k, style):
                    record.seen(event)
                    kind = event["type"]
                    if kind == "citations":
                        sections = {c["n"]: f"{c['source']}#{c['anchor']}" for c in event["items"]}
                    elif kind == "token":
                        parts.append(event["text"])
                    elif kind == "cited":
                        cited = list(event["ns"])
                    elif kind == "done" and source == "upload":
                        event = {**event, "details": record.details()}  # no id: an upload is never kept or rated
                    elif kind == "done":
                        answer_id = str(uuid.uuid4())
                        answers.put(answer_id, {
                            "question": redact(question),
                            "answer": redact("".join(parts)),
                            "retrieved": list(sections.values()),
                            "cited": [sections[n] for n in cited if n in sections],
                            "retrieval": _retrieval_mode(index),
                            "model": settings.generator_model,
                            "access": access,
                            "commit": os.environ.get("RENDER_GIT_COMMIT", ""),
                        })
                        event = {**event, "answer_id": answer_id, "details": record.details()}
                    yield _sse(event)
            except Exception as exc:
                # The stack without the message: a message can carry the question or a key.
                record.status = "error"
                log.error("unexpected error while streaming an answer (%s, request_id=%s)\n%s", type(exc).__name__,
                          record.request_id, "".join(traceback.format_tb(exc.__traceback__)))
                yield _sse({"type": "error", "message": GENERIC_ERROR_MESSAGE})
            finally:
                record.finish()

        return StreamingResponse(
            events(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no", "X-Request-ID": record.request_id},
        )

    @app.post("/feedback", status_code=204)
    def feedback(body: FeedbackRequest, request: Request):
        key = client_key(request, settings.trusted_proxy_hops)
        if not feedback_per_ip.allow(key):
            return JSONResponse(RATE_LIMITED, status_code=429, headers={"Retry-After": "60"})
        answer_id = str(body.answer_id)
        record = answers.get(answer_id)
        if record is None:  # checked before the daily limits, so guessed ids cannot use them up
            raise HTTPException(404, "unknown or expired answer")
        if not feedback_per_ip_day.allow(key) or not feedback_daily.take():
            return JSONResponse(QUOTA_REACHED, status_code=429)
        try:
            store.add({"answer_id": answer_id, "rating": body.rating, **record,
                       "created_at": datetime.now(UTC).isoformat(timespec="seconds")})
        except Exception as exc:  # the message may carry request details; log only its type
            log.warning("feedback store failed (%s)", type(exc).__name__)
            raise HTTPException(503, "feedback could not be stored") from None
        log.info("feedback stored (rating=%s)", body.rating)
        return Response(status_code=204)

    return app


def _retrieval_mode(index: Index) -> str:
    status = getattr(index, "status", None)
    return str(status().get("retrieval", "bm25")) if callable(status) else "bm25"


def _feedback_store(settings: Settings) -> FeedbackStore:
    """Qdrant Cloud when QDRANT_URL is set; otherwise ratings stay in memory (local runs)."""
    if not settings.qdrant_url:
        return MemoryFeedbackStore()
    from backend.feedback import QdrantFeedbackStore
    from rag.qdrant_store import open_client

    return QdrantFeedbackStore(lambda: open_client(settings))


def build_app() -> FastAPI:
    """Production factory: reads env, loads the prebuilt index, requires the Groq key."""
    from rag.bm25 import BM25Index
    from rag.llm import GroqClient

    logging.basicConfig(level=logging.INFO)
    settings = Settings.from_env()
    llm = GroqClient(api_key=settings.require_llm_key(), model=settings.generator_model)
    bm25 = BM25Index.load(Path(settings.index_dir))
    store = _feedback_store(settings)
    verifier, load_embedder = _verifier(settings), _shared_embedder(settings)
    # Restricted documents are loaded only when someone could be allowed to see them.
    internal = None
    if verifier is not None:
        internal = load_internal(Path(settings.internal_dir), None if settings.retrieval == "bm25" else load_embedder,
                                 settings.min_dense_score)
    index = bm25 if settings.retrieval == "bm25" else _retriever(settings, bm25, load_embedder)
    return create_app(settings, index, llm, feedback_store=store, verifier=verifier, internal=internal)


def _verifier(settings: Settings) -> Verifier | None:
    if not (settings.auth_issuer and settings.auth_audience):
        return None
    jwks = settings.auth_jwks_url or settings.auth_issuer.rstrip("/") + "/.well-known/jwks.json"
    if not jwks.startswith("https://"):
        raise ValueError("The signing keys must come from an https address.")
    return Verifier(settings.auth_issuer, settings.auth_audience, jwks, settings.auth_role_claim, settings.auth_staff_role)


def _shared_embedder(settings: Settings):
    """One embedding model for both indexes; loading it twice would not fit the instance."""
    lock, made = threading.Lock(), []

    def load():
        import rag.embed

        with lock:
            if not made:
                made.append(rag.embed.Embedder(cache_dir=settings.model_cache_dir))
        return made[0]

    return load


def _retriever(settings: Settings, bm25, load_embedder=None):
    """Dense from Qdrant (Cloud when QDRANT_URL is set), fused with BM25 (`hybrid`) or alone
    (`dense`). The store opens and the model loads in the background; BM25 serves meanwhile
    and whenever dense is unavailable. The committed vectors are read only for the parity
    check of point 0: the numpy matrix is never searched here (P1e part 3)."""
    import rag.embed
    from rag.dense import DenseIndex, DenseUnavailable
    from rag.hybrid import HybridRetriever

    def open_store():
        if not settings.qdrant_url and not settings.qdrant_path_explicit:
            raise DenseUnavailable("QDRANT_URL is not set")
        import numpy as np

        from rag.qdrant_store import QdrantIndex, open_client

        committed = DenseIndex.load(Path(settings.dense_dir), bm25.chunks)
        vectors = np.stack([committed.vector(i) for i in range(len(committed))])
        return QdrantIndex.open(open_client(settings), bm25.chunks, vectors)

    retriever = HybridRetriever(
        bm25,
        open_store,
        load_embedder or (lambda: rag.embed.Embedder(cache_dir=settings.model_cache_dir)),
        fuse=settings.retrieval == "hybrid",
        min_dense_score=settings.min_dense_score,
    )
    retriever.start()
    return retriever
