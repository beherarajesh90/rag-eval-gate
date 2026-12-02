# P0 Walking Skeleton Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A public URL where a user asks a question about the FastAPI docs and receives a streamed, cited answer, proving the whole free deploy path (HF Space backend, Vercel frontend) before any ranking or eval work starts.

**Architecture:** Offline step clones the FastAPI docs at a pinned commit, chunks markdown by heading, and writes `data/chunks.jsonl`. A BM25 index is built from the chunks at Docker build time. A FastAPI service retrieves top-k chunks, calls Groq with a citation-and-abstention prompt, and streams Server-Sent Events. A Next.js page consumes the stream and shows the answer with its citations.

**Tech Stack:** Python 3.12, `bm25s`, `fastapi`, `uvicorn`, `groq`, `pytest`; Next.js (App Router, TypeScript), `vitest`; Docker; Hugging Face Spaces (Docker SDK); Vercel Hobby.

**Spec:** `docs/superpowers/specs/2026-12-02-rag-eval-gate-design.md`, `PLAN.md` (phase P0), `docs/ARCHITECTURE.md`, `docs/DEPLOYMENT.md`.

## Global Constraints

- Work only inside the nested repo `D:\cheat sheets\AI\projects\RAG\rag-eval-gate`. Before every commit or push run `git rev-parse --show-toplevel`; it must print that path, never `D:/cheat sheets`.
- Branch is `master`; remote `origin` is `https://github.com/beherarajesh90/rag-eval-gate.git`.
- Plain Python with thin libraries. No LangChain, no LlamaIndex.
- Corpus: FastAPI docs only, `docs/en` only, pinned commit SHA recorded in `data/SOURCES.md`.
- Models are config-driven via `rag/config.py` and environment variables; names are verified against provider docs in Task 1 and never hard-coded elsewhere.
- API keys exist only in environment variables or platform secrets. Never log them, never commit them, never put them in the frontend.
- The generator runs on the Groq free tier. The public demo never uses a paid key.
- P0 BM25-only retrieval; no dense retrieval, rerank, or eval harness (those are P1 onward).
- Python: type hints on public functions, `pytest` for tests, one commit per task.
- Windows safety: every file read or write passes `encoding="utf-8"` (the docs contain emoji; cp1252 crashes). Store `source` paths with `Path.as_posix()` so ids and URLs never contain backslashes. The repo has `.gitattributes` with `* text=auto eol=lf` so line endings stay stable (hash-keyed index artifacts in P1 depend on it).
- Index building and unit tests must work with no API key and no network. Only `backend.app.build_app()` requires `GROQ_API_KEY`.
- Importing any module must have no side effects (no env reads, no index loading).
- Redistributing FastAPI docs requires the MIT licence text: keep `data/LICENSE-fastapi.txt` in the repo and in the Space bundle.
- Before writing any Next.js code, read the relevant pages under `frontend/node_modules/next/dist/docs/` (installed version differs from remembered APIs).
- Commit messages end with the trailer lines `Co-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com>` and `Claude-Session: https://claude.ai/code/session_01W5mLJvUF3pwjmr7LQyUuiF`.

## Review Focus

1. Empty, whitespace-only, or oversized question (over 500 characters): API returns 422; the UI never sends it. Tests in Task 7 and Task 10.
2. BM25 returns zero hits for a query: pipeline abstains with the fixed abstention text and makes no LLM call. Test in Task 6.
3. LLM provider error or rate limit before or during streaming: the stream ends with one `error` event and a friendly message, never a hang or a raw stack trace. Test in Task 6 and Task 7.
4. Model cites `[n]` outside the retrieved range or cites nothing: out-of-range citations are dropped; the `citations` event only lists real chunks. Test in Task 5.
5. Daily cap or per-IP limit exceeded: API returns 429 with `{"error": "quota_reached"}` and the UI shows a friendly message instead of a broken stream. Test in Task 7 and Task 10.

## File Structure

```
pyproject.toml            deps, explicit packages, pytest config
.gitignore  .gitattributes  .env.example
rag/
  config.py               Settings from env
  fetch_docs.py           clone docs at pinned SHA, select markdown files
  space_bundle.py         copy deployable files into dist/space
  types.py                Chunk, Hit dataclasses
  chunk.py                resolve_code_includes, chunk_markdown
  build_chunks.py         CLI: data/raw -> data/chunks.jsonl
  bm25.py                 BM25Index (build, search, save, load)
  build_index.py          CLI: chunks.jsonl -> index/bm25
  llm.py                  LLMClient protocol, GroqClient
  generate.py             build_messages, extract_citations, ABSTAIN_TEXT
  pipeline.py             answer_stream
backend/
  app.py                  FastAPI app factory + routes
  limits.py               SlidingWindowLimiter, DailyCap
data/                     data files only, not a Python package
  SOURCES.md              pinned SHA and licence note
  LICENSE-fastapi.txt     MIT licence text, ships with chunks
  chunks.jsonl            generated, committed
deploy/space/README.md    HF Space front matter
Dockerfile
tests/                    mirrors module names
frontend/                 Next.js app (src/lib/sse.ts, src/lib/api.ts, src/app/page.tsx)
```

---

### Task 1: Scaffold and verified provider facts

**Files:**
- Create: `pyproject.toml`, `.gitignore`, `.gitattributes`, `.env.example`, `rag/__init__.py`, `rag/config.py`, `rag/types.py`, `tests/test_config.py`
- Modify: `docs/DEPLOYMENT.md` (add a "Verified on <date>" block)

**Interfaces:**
- Produces: `rag.config.Settings` (frozen dataclass) with fields `groq_api_key: str`, `generator_model: str`, `top_k: int = 6`, `max_question_chars: int = 500`, `daily_cap: int = 200`, `per_ip_per_minute: int = 10`, `allowed_origin: str`, `index_dir: str = "index/bm25"`, `chunks_path: str = "data/chunks.jsonl"`; `Settings.from_env(env: Mapping[str, str] | None = None) -> Settings` (never raises; `groq_api_key` defaults to `""`) and `Settings.require_llm_key() -> str` (returns the key or raises `ValueError` naming `GROQ_API_KEY`).
- Produces: `rag.types.Chunk(id: str, project: str, source: str, heading_path: tuple[str, ...], anchor: str, url: str, text: str)` (`url` is the GitHub link to the page section at the pinned SHA, so nothing downstream needs the SHA) and `rag.types.Hit(chunk: Chunk, score: float, rank: int)`; both frozen dataclasses.

- [ ] **Step 1: Verify provider facts.** Read current Groq docs and pick the generator model: a currently listed open-weight model that supports streaming on the free tier. Record in `docs/DEPLOYMENT.md`: date, model id, free-tier requests/day and tokens/minute limits, and HF Spaces and Vercel Hobby limits relevant to this plan, including the HF per-file size limit without Git LFS and whether Space secrets are available at Docker build time. Result: the block exists and names one `generator_model` value.
- [ ] **Step 2: Write failing tests** in `tests/test_config.py`: `test_settings_from_env_reads_overrides_and_defaults` (env `{"GROQ_API_KEY": "k", "GENERATOR_MODEL": "m", "ALLOWED_ORIGIN": "https://x.app"}` gives `groq_api_key == "k"`, `top_k == 6`, `daily_cap == 200`); `test_settings_from_empty_env_does_not_raise` (`Settings.from_env({}).groq_api_key == ""`); `test_require_llm_key_raises_when_missing` (`ValueError` mentioning `GROQ_API_KEY`).
- [ ] **Step 3: Run** `pytest tests/test_config.py -v`. Expected: FAIL (module missing).
- [ ] **Step 4: Implement** `pyproject.toml` (`[build-system]` requires `setuptools>=68`; `[tool.setuptools] packages = ["rag", "backend"]` listed explicitly so flat-layout auto-discovery cannot fail; Python `>=3.12`; runtime deps `bm25s`, `fastapi`, `uvicorn[standard]`, `groq`; dev deps `pytest`, `httpx`; `[tool.pytest.ini_options] testpaths = ["tests"]`), `.gitattributes` (`* text=auto eol=lf`), `rag/config.py`, `rag/types.py`. `.gitignore` excludes `.env`, `data/raw/`, `index/`, `dist/`, `__pycache__/`, `.venv/`, `frontend/node_modules/`, `frontend/.next/`. `.env.example` lists every env var name with the verified model id and no secrets.
- [ ] **Step 5: Run** `pip install -e ".[dev]"` then `pytest tests/test_config.py -v`. Expected: PASS.
- [ ] **Step 6: Commit** `chore: scaffold project and record verified provider limits`.

---

### Task 2: Fetch FastAPI docs at a pinned SHA and inspect them

**Files:**
- Create: `rag/fetch_docs.py`, `data/SOURCES.md`, `data/LICENSE-fastapi.txt`, `tests/test_fetch_docs.py`
- Modify: `docs/DECISIONS.md` (record ingestion findings under open question 6)

**Interfaces:**
- Produces: `rag.fetch_docs.select_markdown_files(repo_root: Path) -> list[Path]` (sorted `.md` files under `docs/en/docs`, excluding translations); `rag.fetch_docs.fetch_fastapi_docs(dest: Path, sha: str) -> Path` (sparse clone of `fastapi/fastapi` at `sha`, returns the repo root); `rag.fetch_docs.FASTAPI_SHA: str` constant used only by `rag.build_chunks`.

- [ ] **Step 1: Write failing test `test_select_markdown_files_returns_sorted_english_markdown_only`** using `tmp_path` as repo root with `docs/en/docs/a.md`, `docs/en/docs/tutorial/b.md`, `docs/de/docs/c.md`, `docs/en/docs/img.png`; assert the result is `[a.md, tutorial/b.md]` only.
- [ ] **Step 2: Run** `pytest tests/test_fetch_docs.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement** `select_markdown_files` and `fetch_fastapi_docs` (use `git` via `subprocess`: `clone --filter=blob:none --no-checkout`, sparse-checkout of `docs/en` and `docs_src`, `checkout <sha>`). Choose `FASTAPI_SHA` as the current default-branch HEAD at implementation time and write it, the date, and the MIT licence note into `data/SOURCES.md`, and copy the upstream `LICENSE` file text to `data/LICENSE-fastapi.txt`.
- [ ] **Step 4: Run** the test. Expected: PASS.
- [ ] **Step 5: Fetch for real** into `data/raw/` and inspect: (a) count of `.md` files; (b) the exact include-directive syntax used for code (search for `docs_src`), with three examples; (c) whether any page is a stub. Record counts, the exact directive regex needed, and examples in `docs/DECISIONS.md`. Result: the findings are written down.
- [ ] **Step 6: Commit** `feat: fetch FastAPI docs at pinned SHA and record ingestion findings`.

---

### Task 3: Heading-aware chunker with code-include resolution

**Files:**
- Create: `rag/chunk.py`, `tests/test_chunk.py`

**Interfaces:**
- Consumes: `rag.types.Chunk`.
- Produces: `rag.chunk.resolve_code_includes(text: str, md_path: Path, repo_root: Path) -> str` replaces each include directive (syntax recorded in Task 2) with a fenced code block of the referenced file; a missing file leaves a `[missing code: <path>]` marker.
- Produces: `rag.chunk.slugify(heading: str) -> str` (lowercase, spaces to hyphens, drop punctuation, as mkdocs does).
- Produces: `rag.chunk.chunk_markdown(text: str, source: str, project: str, page_url: str, max_words: int = 400) -> list[Chunk]`. Splits at `#`/`##`/`###` headings, never inside fenced code; a section over `max_words` splits on blank lines; `heading_path` is the stack of headings, `anchor` is `slugify` of the deepest heading, `id` is `f"{project}:{source}#{anchor}:{n}"` with `n` the part index within that section; `url` is `f"{page_url}#{anchor}"`.

- [ ] **Step 1: Write failing tests:**
  - `test_slugify_matches_mkdocs_style`: `"Path Parameters & Types"` -> `"path-parameters-types"`.
  - `test_chunk_markdown_splits_on_headings_and_tracks_path`: two `##` sections under one `#`; assert `heading_path` of the second is `("Title", "Second")` and anchors are `title`/`second`.
  - `test_chunk_markdown_keeps_fenced_code_intact`: a `#` line inside a ``` fence is not treated as a heading.
  - `test_chunk_markdown_splits_oversized_section`: 900-word section yields at least 3 chunks, each at most 400 words, ids unique.
  - `test_resolve_code_includes_inlines_file_and_marks_missing`: tmp repo with `docs_src/x/t.py`; directive inlined as a ```python fence; a second directive to a missing file produces `[missing code: ...]`.
  - `test_chunk_markdown_empty_text_returns_empty_list`.
  - `test_chunk_markdown_sets_url_from_page_url_and_anchor`: `page_url="https://x/p.md"` and heading `Second` gives `url == "https://x/p.md#second"`.
  - `test_chunk_markdown_handles_emoji_and_non_ascii_text` (no exception, text preserved).
- [ ] **Step 2: Run** `pytest tests/test_chunk.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement** the three functions using the directive regex recorded in Task 2. Word count approximates tokens (`len(text.split())`); note this in a docstring.
- [ ] **Step 4: Run** the tests. Expected: PASS.
- [ ] **Step 5: Commit** `feat: add heading-aware markdown chunker with code includes`.

---

### Task 4: Build chunks file and BM25 index

**Files:**
- Create: `rag/build_chunks.py`, `rag/bm25.py`, `rag/build_index.py`, `tests/test_build_chunks.py`, `tests/test_bm25.py`, `tests/test_build_index.py`
- Create (generated, committed): `data/chunks.jsonl`

**Interfaces:**
- Consumes: `rag.fetch_docs.select_markdown_files`, `rag.fetch_docs.FASTAPI_SHA`, `rag.chunk.*`, `rag.types.*`.
- Produces: `rag.build_chunks.build_chunks(repo_root: Path, project: str, sha: str) -> list[Chunk]` (`source` is the repo-relative posix path; `page_url` is `https://github.com/fastapi/fastapi/blob/<sha>/<source>`), `write_chunks(chunks: list[Chunk], path: Path) -> None`, `read_chunks(path: Path) -> list[Chunk]` (JSON Lines, `heading_path` stored as a list); `python -m rag.build_chunks` regenerates `data/chunks.jsonl` from `data/raw/`.
- Produces: `rag.bm25.BM25Index.build(chunks: list[Chunk]) -> BM25Index`; `.search(query: str, k: int, project: str | None = None) -> list[Hit]` (ranks start at 1, empty list when no term matches or query is blank); `.save(dir: Path) -> None`; `BM25Index.load(dir: Path) -> BM25Index`.
- Produces: `python -m rag.build_index` reads `Settings.chunks_path`, writes `Settings.index_dir`; it uses `Settings.from_env` only and works with an empty environment.

- [ ] **Step 1: Write failing tests:**
  - `test_write_then_read_chunks_roundtrip`.
  - `test_build_chunks_assigns_project_and_relative_source` on a tmp repo with one page; also asserts no `"\\"` appears in any `source`, `id`, or `url`, and that `url` starts with the pinned-SHA GitHub prefix.
  - `test_build_index_runs_with_empty_env_and_writes_index_dir` (`monkeypatch` clears env; chunks fixture in `tmp_path`).
  - `test_bm25_ranks_matching_chunk_first`: three toy chunks ("path parameters", "query parameters", "response model"); query `"query parameters"` ranks the second first.
  - `test_bm25_project_filter_excludes_other_projects`.
  - `test_bm25_blank_or_unmatched_query_returns_empty`.
  - `test_bm25_save_load_roundtrip_gives_same_results`.
- [ ] **Step 2: Run** `pytest tests/test_build_chunks.py tests/test_bm25.py tests/test_build_index.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement** the modules. `BM25Index` wraps `bm25s` with English stopwords and keeps the chunk list alongside (store chunks as JSON in the saved directory).
- [ ] **Step 4: Run** the tests. Expected: PASS.
- [ ] **Step 5: Generate** `data/chunks.jsonl` from `data/raw/` and check: file size under 10 MB (or the HF no-LFS limit recorded in Task 1, whichever is lower; use LFS if it cannot fit), chunk count printed, and a spot-check that three random chunks read sensibly and no chunk exceeds 400 words. Record size and count in `data/SOURCES.md`.
- [ ] **Step 6: Commit** `feat: build chunks file and BM25 index`.

---

### Task 5: Prompt building, citation extraction, LLM client

**Files:**
- Create: `rag/llm.py`, `rag/generate.py`, `tests/test_generate.py`, `tests/test_llm.py`

**Interfaces:**
- Consumes: `rag.types.Hit`, `rag.config.Settings`.
- Produces: `rag.llm.LLMClient` Protocol with `stream(messages: list[dict[str, str]]) -> Iterator[str]` (yields text deltas); `rag.llm.GroqClient(api_key: str, model: str)` implementing it with `stream=True`, temperature 0, and `max_tokens=700`; `rag.llm.LLMError(Exception)` raised for any provider failure with a user-safe message.
- Produces: `rag.generate.ABSTAIN_TEXT = "I can't answer that from the FastAPI docs I have."`; `rag.generate.build_messages(question: str, hits: list[Hit]) -> list[dict[str, str]]` (system rules: answer only from numbered context, cite as `[n]`, otherwise reply with exactly `ABSTAIN_TEXT`; context lists `[n] <source>#<anchor>` then text); `rag.generate.extract_citations(answer: str, n_hits: int) -> list[int]` (sorted unique 1-based ints within range).

- [ ] **Step 1: Write failing tests:**
  - `test_build_messages_numbers_context_and_includes_rules`: two hits produce `[1]` and `[2]` in the user message, the system message contains `ABSTAIN_TEXT`.
  - `test_build_messages_keeps_question_out_of_system_message`.
  - `test_extract_citations_returns_sorted_unique_in_range`: `"a [2] b [1][2] c"` with `n_hits=3` gives `[1, 2]`.
  - `test_extract_citations_drops_out_of_range_and_handles_none`: `"x [9] [0]"` with `n_hits=3` gives `[]`; `"no cites"` gives `[]`.
  - `test_groq_client_wraps_provider_errors_in_llmerror`: patch the SDK call to raise; assert `LLMError` and that the message does not contain the API key.
- [ ] **Step 2: Run** `pytest tests/test_generate.py tests/test_llm.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement** the modules.
- [ ] **Step 4: Run** the tests. Expected: PASS.
- [ ] **Step 5: Commit** `feat: add prompt builder, citation parser, and Groq client`.

---

### Task 6: Pipeline event stream

**Files:**
- Create: `rag/pipeline.py`, `tests/test_pipeline.py`

**Interfaces:**
- Consumes: `BM25Index.search`, `build_messages`, `extract_citations`, `ABSTAIN_TEXT`, `LLMClient`, `LLMError`.
- Produces: `rag.pipeline.answer_stream(question: str, project: str | None, index: BM25Index, llm: LLMClient, k: int) -> Iterator[dict]`. Events in order: `{"type": "citations", "items": [{"n": int, "source": str, "anchor": str, "snippet": str, "url": str}]}` (all retrieved hits, `snippet` first 200 chars), then zero or more `{"type": "token", "text": str}`, then `{"type": "cited", "ns": list[int]}` (from `extract_citations` over the full answer), then `{"type": "done"}`. On `LLMError` the stream emits `{"type": "error", "message": str}` and stops. `url` is `Chunk.url`; the pipeline never imports anything about the SHA.

- [ ] **Step 1: Write failing tests** with a fake `index` and fake `llm`:
  - `test_stream_emits_citations_then_tokens_then_cited_then_done`.
  - `test_cited_event_drops_out_of_range_numbers`: fake LLM text cites `[1]` and `[9]` with two hits; `cited.ns == [1]`.
  - `test_zero_hits_abstains_without_calling_llm`: fake LLM raises if called; stream is `citations(items=[])`, a single `token` with `ABSTAIN_TEXT`, `cited(ns=[])`, `done`.
  - `test_llm_error_emits_error_event_and_stops`: fake LLM raises `LLMError("busy")` on the first delta; last event is `error`, no `done`.
  - `test_llm_error_midstream_keeps_prior_tokens_then_error`.
- [ ] **Step 2: Run** `pytest tests/test_pipeline.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement** `answer_stream`.
- [ ] **Step 4: Run** the tests. Expected: PASS.
- [ ] **Step 5: Commit** `feat: add RAG pipeline event stream`.

---

### Task 7: API with SSE and minimal abuse guards

**Files:**
- Create: `backend/__init__.py`, `backend/limits.py`, `backend/app.py`, `tests/test_limits.py`, `tests/test_app.py`

**Interfaces:**
- Consumes: `rag.pipeline.answer_stream`, `Settings`, `BM25Index.load`, `GroqClient`.
- Produces: `backend.limits.SlidingWindowLimiter(max_events: int, window_seconds: float, clock: Callable[[], float] = time.monotonic)` with `.allow(key: str) -> bool`; `backend.limits.DailyCap(limit: int, clock: Callable[[], float] = time.time)` with `.take() -> bool` (resets at UTC midnight).
- Produces: `backend.app.create_app(settings: Settings, index: BM25Index, llm: LLMClient) -> FastAPI` (pure, used by tests) and `backend.app.build_app() -> FastAPI` (reads env, loads the index, calls `Settings.require_llm_key()`, builds `GroqClient`); there is no module-level `app`, so importing `backend.app` has no side effects. Run with `uvicorn backend.app:build_app --factory`. The stream response sets `Cache-Control: no-cache` and `X-Accel-Buffering: no`. Routes: `GET /health` returns `{"status": "ok", "chunks": int}`; `POST /query` with JSON `{"question": str, "project": "fastapi" | null}` returns `text/event-stream` where each event is `data: <json>\n\n` using the pipeline event dicts. CORS allows only `settings.allowed_origin`. Never logs the question text beyond its length.

- [ ] **Step 1: Write failing tests:**
  - `test_sliding_window_blocks_after_max_and_recovers_with_clock`.
  - `test_daily_cap_blocks_after_limit_and_resets_next_day`.
  - `test_health_reports_chunk_count`.
  - `test_query_streams_sse_events_in_order` (TestClient, fake index and llm; parse `data:` lines).
  - `test_query_rejects_empty_whitespace_and_oversize_question_with_422`.
  - `test_query_rate_limit_returns_429_quota_reached` (per-IP limit of 2 per minute; third call gets 429 and body `{"error": "quota_reached"}`).
  - `test_query_daily_cap_returns_429_quota_reached`.
  - `test_cors_only_allows_configured_origin`.
  - `test_llm_error_arrives_as_error_event_with_200_stream` (error after streaming began cannot change status).
  - `test_importing_backend_app_needs_no_env_or_index` (import in a clean env succeeds).
  - `test_stream_response_disables_buffering_headers`.
  - `test_per_ip_key_uses_rightmost_forwarded_for_value` (`X-Forwarded-For: 1.1.1.1, 2.2.2.2` is keyed as `2.2.2.2`, so a client-supplied left value cannot dodge the limit).
- [ ] **Step 2: Run** `pytest tests/test_limits.py tests/test_app.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement** the modules. Validate with a pydantic model (`min_length=1` after strip, `max_length` from settings). Per-IP key comes from the rightmost `X-Forwarded-For` value (the one the proxy appended) when present, else the client host; the daily cap is the real backstop and Task 9 confirms how the HF proxy sets the header.
- [ ] **Step 4: Run** the tests. Expected: PASS.
- [ ] **Step 5: Run locally** with a real key: build the index (`python -m rag.build_index`), `uvicorn backend.app:build_app --factory --port 7860` (with `GROQ_API_KEY`, `GENERATOR_MODEL`, `ALLOWED_ORIGIN` set), then `curl -N -X POST localhost:7860/query -H "Content-Type: application/json" -d '{"question":"How do I declare a path parameter?"}'`. Expected: a `citations` event, token events, a `done` event, and at least one `[n]` in the text. Also ask an off-topic question (for example "What is the capital of France?") and expect the abstention text.
- [ ] **Step 6: Commit** `feat: add streaming query API with rate limit and daily cap`.

---

### Task 8: Docker image and Space bundle

**Files:**
- Create: `Dockerfile`, `rag/space_bundle.py`, `deploy/space/README.md`, `tests/test_space_bundle.py`

**Interfaces:**
- Consumes: repo layout above.
- Produces: `rag.space_bundle.build_bundle(repo_root: Path, out_dir: Path) -> list[Path]` (CLI: `python -m rag.space_bundle dist/space`) copies `Dockerfile`, `pyproject.toml`, `rag/`, `backend/`, `data/chunks.jsonl`, `data/LICENSE-fastapi.txt`, and `deploy/space/README.md` (as `README.md`) into `out_dir` and returns the files written; it must not copy `.env`, `data/raw/`, `tests/`, `docs/`, or `frontend/`.
- `deploy/space/README.md` has the HF front matter: `title: rag-eval-gate`, `sdk: docker`, `app_port: 7860`.
- `Dockerfile`: Python 3.12 slim base; non-root user with uid 1000; installs the package without dev deps; runs `python -m rag.build_index` at build time with no API key in the environment; `CMD` runs `uvicorn backend.app:build_app --factory --host 0.0.0.0 --port 7860`.

- [ ] **Step 1: Write failing tests:** `test_bundle_contains_required_files` and `test_bundle_excludes_secrets_raw_data_tests_docs_frontend` on a tmp repo fixture that includes a decoy `.env`, `data/raw/x.md`, `tests/t.py`, `docs/d.md`, `frontend/f.ts`.
- [ ] **Step 2: Run** `pytest tests/test_space_bundle.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement** the script, the front matter file, and the Dockerfile.
- [ ] **Step 4: Run** the tests. Expected: PASS.
- [ ] **Step 5: Build and run the image** if Docker is installed: `python -m rag.space_bundle dist/space` then `docker build -t rag-eval-gate dist/space` and `docker run -p 7860:7860 -e GROQ_API_KEY=... -e GENERATOR_MODEL=... -e ALLOWED_ORIGIN=http://localhost:3000 rag-eval-gate`; `curl localhost:7860/health` expects `{"status":"ok","chunks":<n>}`. If Docker is not installed, say so and defer this check to the Space build in Task 9.
- [ ] **Step 6: Commit** `feat: add Dockerfile and Space bundle script`.

---

### Task 9: Deploy backend to a Hugging Face Space

**Files:**
- Modify: `docs/DEPLOYMENT.md` (record the Space URL and the date), `docs/TASKS.md` (tick P0 items)

Requires the owner's accounts; stop and ask before each step marked (owner).

- [ ] **Step 1 (owner): Create the Space.** In Hugging Face create a new Space, SDK Docker, public, named `rag-eval-gate`. Add secrets `GROQ_API_KEY`, `GENERATOR_MODEL`, and variable `ALLOWED_ORIGIN` (placeholder `*` is not allowed; use `http://localhost:3000` until Task 11 sets the Vercel URL).
- [ ] **Step 2: Build the bundle** with `python -m rag.space_bundle dist/space` and list its files; confirm no `.env` or `data/raw`.
- [ ] **Step 3 (owner): Upload the bundle** with `huggingface_hub.upload_folder(folder_path="dist/space", repo_id="<owner>/rag-eval-gate", repo_type="space")` (or `hf upload`) using an HF access token with write scope. Do not `git init` and force-push: a UI-created Space already has an initial commit, and the upload API handles large files.
- [ ] **Step 4: Verify** after the build finishes: `curl https://<space-url>/health` returns chunk count; `curl -N` the streaming request from Task 7 and confirm tokens arrive incrementally, not all at once at the end (if buffered, record it and fix before Task 10); a question the docs do not cover abstains. Temporarily log `X-Forwarded-For` once to confirm how the HF proxy sets it, then remove the logging.
- [ ] **Step 5: Record** the Space URL and results in `docs/DEPLOYMENT.md`; tick the backend items in `docs/TASKS.md`; commit `docs: record Space deployment` and push.

---

### Task 10: Frontend chat

**Files:**
- Create: `frontend/` (Next.js app via `npx create-next-app@latest frontend --ts --app --eslint --src-dir --import-alias "@/*" --use-npm --yes`; pass `--yes` or set every flag explicitly so the CLI never prompts), `frontend/src/lib/sse.ts`, `frontend/src/lib/api.ts`, `frontend/src/lib/sse.test.ts`, `frontend/src/lib/api.test.ts`, `frontend/.env.example`
- Modify: `frontend/src/app/page.tsx`, `frontend/package.json` (add `vitest` and a `test` script)

**Interfaces:**
- Produces: `parseSSE(buffer: string): { events: QueryEvent[]; rest: string }` parses complete `data: <json>\n\n` frames and returns the unparsed remainder (handles frames split across network chunks).
- Produces: `type QueryEvent = {type: "citations"; items: Citation[]} | {type: "token"; text: string} | {type: "cited"; ns: number[]} | {type: "done"} | {type: "error"; message: string}`; `type Citation = {n: number; source: string; anchor: string; snippet: string; url: string}`.
- Produces: `streamQuery(question: string, onEvent: (e: QueryEvent) => void, opts?: {apiUrl?: string; signal?: AbortSignal}): Promise<void>` posts to `${NEXT_PUBLIC_API_URL}/query`; HTTP 429 with `{"error":"quota_reached"}` calls `onEvent({type:"error", message:"Demo quota reached for now. Try again later."})`; network failure calls `onEvent` with an error event.
- Page: question input (max 500 characters, submit disabled when blank), streamed answer, citation list linking to `url` where items named in the `cited` event are highlighted and the rest are shown as "also retrieved", an inline "server waking up, can take about 30 seconds" note while waiting for the first event.

- [ ] **Step 1: Scaffold** the app, then read the relevant pages under `frontend/node_modules/next/dist/docs/` (App Router pages, client components, environment variables). Add vitest.
- [ ] **Step 2: Write failing tests:**
  - `parseSSE returns complete events and keeps partial remainder`.
  - `parseSSE handles two events in one chunk`.
  - `parseSSE ignores malformed JSON frame without throwing`.
  - `streamQuery maps 429 quota_reached to a friendly error event` (mock `fetch`).
  - `streamQuery maps network failure to an error event`.
- [ ] **Step 3: Run** `npm test` in `frontend/`. Expected: FAIL.
- [ ] **Step 4: Implement** `sse.ts`, `api.ts`, and the page. Render model text as plain text (no HTML injection). Blank or over-500-character input never calls the API.
- [ ] **Step 5: Run** `npm test` (expected PASS), `npm run lint`, and `npm run build` (expected success).
- [ ] **Step 6: Manual check** with `NEXT_PUBLIC_API_URL` set to the Space URL: `npm run dev`, ask a question, see streamed text and citations; confirm the cold-start note appears while waiting.
- [ ] **Step 7: Commit** `feat: add streaming chat frontend`.

---

### Task 11: Deploy frontend to Vercel and close P0

**Files:**
- Modify: `docs/DEPLOYMENT.md`, `docs/TASKS.md`, `README.md` (live demo link)

Requires the owner's Vercel account.

- [ ] **Step 1 (owner): Import the GitHub repo** `beherarajesh90/rag-eval-gate` in Vercel with Root Directory `frontend`, and set `NEXT_PUBLIC_API_URL` to the Space URL.
- [ ] **Step 2 (owner): Set `ALLOWED_ORIGIN`** in the Space to the Vercel production URL and restart the Space.
- [ ] **Step 3: Verify the exit criterion** from a private browser window: the Vercel URL answers a FastAPI question with streamed text and clickable citations; an off-topic question abstains; opening the URL after the Space slept shows the wake-up note then an answer; DevTools shows no CORS error.
- [ ] **Step 4: Record** both URLs and verification results in `docs/DEPLOYMENT.md`, add the live link to `README.md`, tick every P0 item in `docs/TASKS.md`.
- [ ] **Step 5: Commit** `docs: close P0 with live demo links` and push to `master`.

## Self-Review

- Spec coverage: P0 exit (public URL answers with citations) is Task 11; chunking and ingestion gotchas (docs/en only, include directives, stubs) are Tasks 2 and 3; streaming is Tasks 6, 7, 10; Docker/HF path is Tasks 8 and 9; minimal abuse guards pulled forward from P4 because a public Groq key is exposed from day one (Task 7). Defects found in the advisor review and fixed here: key-free index build, `build_app` factory, explicit package list, `url` stored on chunks, Windows encoding/path/EOL rules, `upload_folder` deploy, rightmost forwarded IP, unbuffered SSE, `--yes` scaffold, and the `cited` event. Deferred on purpose: dense retrieval, rerank, evals, Turnstile, Langfuse, PII redaction, preset cache (P1 to P4).
- Type consistency: `Chunk`, `Hit`, `Settings`, `BM25Index`, `LLMClient`, `LLMError`, `answer_stream`, and the SSE event shapes use the same names in every task that consumes them.
- Proportion: tasks specify signatures, test names, and values; bodies are left to the implementer.
