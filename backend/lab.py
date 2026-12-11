"""Ingestion Lab API (P1b, D14): upload a document, see how it loads, chunks and retrieves.

POST /lab/documents                  multipart `file` (.md, .pdf, .html): load report and text
POST /lab/documents/url              {url}: the same, for a public web page (backend/url_fetch.py)
POST /lab/documents/{id}/chunks      {strategy, size, overlap}: chunks and chunk statistics
POST /lab/documents/{id}/search      {question, strategy, size, overlap, k}: BM25 hits

These routes call no LLM; the assistant can (POST /query with `document`). Nothing is stored: a document lives in this process's memory for up
to 60 minutes, or until newer uploads evict it, or until the free instance sleeps. Logs
record only sizes, counts and timings, never the file name, a link or the text. The session id
(random, 128 bits or more) is the only access control, and there is no list endpoint.

Uploads over 1 MB are spooled by Starlette to a temporary file for the length of the
request; it is deleted when the request ends.
"""

from __future__ import annotations

import io
import logging
import secrets
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import PurePosixPath
from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from starlette.datastructures import UploadFile

from backend import url_fetch
from backend.limits import DailyCap, SlidingWindowLimiter
from rag.bm25 import BM25Index
from rag.chunk import approx_tokens
from rag.chunk_stats import chunk_stats
from rag.chunkers import chunk
from rag.document import Document, LoadError
from rag.generate import MAX_CONTEXT_TOKENS
from rag.loaders.registry import SUPPORTED, load_bytes
from rag.types import Chunk, Hit

log = logging.getLogger(__name__)

MAX_UPLOAD_BYTES = 5 * 1024 * 1024
MAX_PDF_PAGES = 50
MAX_TEXT_CHARS = 300_000
SESSION_TTL_SECONDS = 60 * 60
MAX_SESSIONS = 20
CHUNKINGS_PER_SESSION = 4
URL_FETCHES_AT_ONCE = 2  # each holds a worker thread and a page in memory for up to 10 seconds
RATE_LIMITED = {"error": "rate_limited"}
GONE_MESSAGE = "This document is no longer in memory. Upload it again."

Strategy = Literal["heading", "fixed", "recursive"]
ChunkKey = tuple[str, int, int]


class UrlParams(BaseModel):
    url: str = Field(min_length=1, max_length=url_fetch.MAX_URL_CHARS)


class ChunkParams(BaseModel):
    strategy: Strategy = "heading"
    size: int = 256
    overlap: int = 0


class SearchParams(ChunkParams):
    question: str = Field(min_length=1, max_length=500)
    k: int = Field(default=5, ge=1, le=10)


@dataclass
class _Session:
    doc: Document
    created: float
    chunkings: OrderedDict[ChunkKey, tuple[list[Chunk], BM25Index | None]] = field(default_factory=OrderedDict)


class DocumentRetriever:
    """Search one uploaded document, for the assistant (D30).

    A document that fits the model's context is sent whole, so a question that shares no word
    with it ("summarise this") still gets an answer. A longer one is searched by keywords.
    """

    def __init__(self, chunks: list[Chunk], index: BM25Index | None) -> None:
        self._chunks, self._index = chunks, index
        # What the answer's details and the log call it: "whole" when nothing is searched.
        self.mode = "whole" if sum(approx_tokens(c.text) for c in chunks) <= MAX_CONTEXT_TOKENS else "bm25"

    def search(self, query: str, k: int, project: str | None = None) -> list[Hit]:
        if self.mode == "whole":
            return [Hit(c, 0.0, n) for n, c in enumerate(self._chunks, start=1)]
        return self._index.search(query, k) if self._index is not None else []


class LabSessions:
    """In-memory documents: each readable for `ttl_seconds`; the oldest goes when full."""

    def __init__(self, max_sessions: int = MAX_SESSIONS, ttl_seconds: float = SESSION_TTL_SECONDS,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self._max, self._ttl, self._clock = max_sessions, ttl_seconds, clock
        self._items: OrderedDict[str, _Session] = OrderedDict()
        self._lock = threading.Lock()

    def put(self, doc: Document) -> str:
        sid = secrets.token_urlsafe(24)
        with self._lock:
            self._items[sid] = _Session(doc, self._clock())
            while len(self._items) > self._max:
                self._items.popitem(last=False)
        return sid

    def get(self, sid: str) -> _Session | None:
        with self._lock:
            s = self._items.get(sid)
            if s is not None and self._clock() - s.created >= self._ttl:
                del self._items[sid]
                return None
            return s

    def retriever(self, sid: str) -> DocumentRetriever | None:
        """The document with the Lab's default chunking, or None once it is gone."""
        found = self.chunking(sid, ChunkParams())
        return None if found is None else DocumentRetriever(found[1], found[2])

    def chunking(self, sid: str, p: ChunkParams) -> tuple[Document, list[Chunk], BM25Index | None] | None:
        """Chunks and a BM25 index for one parameter set, cached for the last few sets."""
        s = self.get(sid)
        if s is None:
            return None
        key = (p.strategy, p.size, p.overlap)
        with self._lock:
            cached = s.chunkings.get(key)
            if cached is not None:
                s.chunkings.move_to_end(key)
                return s.doc, *cached
        chunks = chunk(s.doc, p.strategy, size=p.size, overlap=p.overlap)  # ValueError on bad parameters
        index = BM25Index.build(chunks) if chunks else None
        with self._lock:
            s.chunkings[key] = (chunks, index)
            while len(s.chunkings) > CHUNKINGS_PER_SESSION:
                s.chunkings.popitem(last=False)
        return s.doc, chunks, index


class TooLarge(Exception):
    pass


def load_upload(data: bytes, filename: str) -> Document:
    """Load an upload within the Lab's limits. Raises TooLarge or LoadError (safe messages)."""
    if PurePosixPath(filename).suffix.lower() == ".pdf":
        try:
            from pypdf import PdfReader

            pages = len(PdfReader(io.BytesIO(data)).pages)
        except Exception:
            pages = 0  # unreadable or encrypted: the loader gives the precise message
        if pages > MAX_PDF_PAGES:
            raise TooLarge(f"This PDF has {pages} pages; the Lab takes at most {MAX_PDF_PAGES}.")
    doc = load_bytes(data, filename)
    if len(doc.text) > MAX_TEXT_CHARS:
        raise TooLarge(f"This document has {len(doc.text):,} characters of text; the Lab takes at most {MAX_TEXT_CHARS:,}.")
    if not doc.text.strip():
        raise LoadError("No text found in this file. Scanned PDFs need OCR, which the Lab does not do yet.")
    return doc


def _doc_json(sid: str, doc: Document) -> dict[str, Any]:
    return {
        "id": sid,
        "loader": doc.report.loader,
        "title": doc.title,
        "chars": len(doc.text),
        "text": doc.text,
        "sections": [{"heading_path": list(s.heading_path), "level": s.level, "page": s.page, "chars": s.end - s.start}
                     for s in doc.sections],
        "dropped": list(doc.report.dropped),
        "warnings": list(doc.report.warnings),
    }


def lab_router(settings: Any, sessions: LabSessions, key_of: Callable[[Request], str]) -> APIRouter:
    router = APIRouter(prefix="/lab")
    uploads = SlidingWindowLimiter(settings.lab_uploads_per_minute, 60)
    uploads_day = SlidingWindowLimiter(settings.lab_uploads_per_day, 24 * 60 * 60)
    calls = SlidingWindowLimiter(settings.lab_calls_per_minute, 60)
    # Visitors' addresses can be rotated, so links also have a limit that none of them can raise.
    urls_day = DailyCap(settings.lab_urls_per_day)
    fetching = threading.BoundedSemaphore(URL_FETCHES_AT_ONCE)

    async def _load(data: bytes, filename: str) -> tuple[str, Document]:
        try:
            doc = await run_in_threadpool(load_upload, data, filename)
        except TooLarge as e:
            raise HTTPException(413, str(e)) from e
        except LoadError as e:
            raise HTTPException(422, str(e)) from e
        return sessions.put(doc), doc

    def _found(sid: str, p: ChunkParams):
        try:
            got = sessions.chunking(sid, p)
        except ValueError as e:
            raise HTTPException(422, str(e)) from e
        if got is None:
            raise HTTPException(404, GONE_MESSAGE)
        return got

    @router.post("/documents", status_code=201)
    async def upload(request: Request):
        key = key_of(request)
        if not uploads.allow(key) or not uploads_day.allow(key):
            return JSONResponse(RATE_LIMITED, status_code=429, headers={"Retry-After": "60"})
        length = request.headers.get("content-length")
        if length is None:
            raise HTTPException(411, "Content-Length is required.")
        if int(length) > MAX_UPLOAD_BYTES + 64 * 1024:  # checked before the body is read
            raise HTTPException(413, f"Files up to {MAX_UPLOAD_BYTES // (1024 * 1024)} MB.")
        async with request.form(max_files=1, max_fields=2) as form:
            upload = form.get("file")
            if not isinstance(upload, UploadFile) or not upload.filename:
                raise HTTPException(422, "Send the document as the multipart field `file`.")
            filename = upload.filename
            data = await upload.read(MAX_UPLOAD_BYTES + 1)
        if len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(413, f"Files up to {MAX_UPLOAD_BYTES // (1024 * 1024)} MB.")
        if PurePosixPath(filename).suffix.lower() not in SUPPORTED:
            raise HTTPException(415, "Supported files: .md, .markdown, .pdf, .html, .htm.")
        began = time.perf_counter()
        sid, doc = await _load(data, filename)
        log.info("lab upload: %s, %d bytes, %d chars, %d sections, %.0f ms", doc.report.loader, len(data),
                 len(doc.text), len(doc.sections), (time.perf_counter() - began) * 1000)
        return _doc_json(sid, doc)

    @router.post("/documents/url", status_code=201)
    async def from_url(p: UrlParams, request: Request):
        key = key_of(request)
        if not uploads.allow(key) or not uploads_day.allow(key):
            return JSONResponse(RATE_LIMITED, status_code=429, headers={"Retry-After": "60"})
        began = time.perf_counter()

        def fetch() -> url_fetch.Fetched | None:
            # The slot is taken and freed in the worker thread, so a visitor who leaves can neither
            # keep it nor free it while the fetch runs. The shared daily cap counts real fetches only.
            if not fetching.acquire(blocking=False):
                return None
            try:
                return url_fetch.fetch(p.url) if urls_day.take() else None
            finally:
                fetching.release()

        try:
            url_fetch.check_url(p.url)
            page = await run_in_threadpool(fetch)
        except url_fetch.FetchError as e:
            log.info("lab url: not fetched (%s), %.0f ms", type(e).__name__, (time.perf_counter() - began) * 1000)
            raise HTTPException(413 if isinstance(e, url_fetch.TooBig) else 422, str(e)) from e
        if page is None:
            return JSONResponse(RATE_LIMITED, status_code=429, headers={"Retry-After": "60"})
        suffix = url_fetch.suffix_for(page.content_type, page.url)
        if suffix is None:
            raise HTTPException(415, "That link is not a web page, PDF or markdown file.")
        sid, doc = await _load(page.data, url_fetch.filename_for(page.url, suffix))
        log.info("lab url: %s, %d bytes, %d chars, %d sections, %.0f ms", doc.report.loader, len(page.data),
                 len(doc.text), len(doc.sections), (time.perf_counter() - began) * 1000)
        return _doc_json(sid, doc)

    @router.post("/documents/{sid}/chunks")
    async def chunks(sid: str, p: ChunkParams, request: Request):
        if not calls.allow(key_of(request)):
            return JSONResponse(RATE_LIMITED, status_code=429, headers={"Retry-After": "60"})
        doc, cs, _ = await run_in_threadpool(_found, sid, p)
        stats = chunk_stats(doc, cs)
        return {
            "stats": asdict(stats),
            "chunks": [{"n": n, "heading": " > ".join(c.heading_path), "tokens": approx_tokens(c.text), "text": c.text}
                       for n, c in enumerate(cs, start=1)],
        }

    @router.post("/documents/{sid}/search")
    async def search(sid: str, p: SearchParams, request: Request):
        if not calls.allow(key_of(request)):
            return JSONResponse(RATE_LIMITED, status_code=429, headers={"Retry-After": "60"})
        _, cs, index = await run_in_threadpool(_found, sid, p)
        hits = index.search(p.question, p.k) if index is not None else []
        position = {id(c): n for n, c in enumerate(cs, start=1)}
        return {"method": "bm25", "hits": [{"n": position[id(h.chunk)], "score": round(h.score, 3), "rank": h.rank} for h in hits]}

    return router
