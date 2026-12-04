# P1e part 3: Serve from Qdrant Cloud, dense alone

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task by task. Steps use checkbox (`- [ ]`) syntax.

**Goal:** the live backend answers from Qdrant Cloud with dense retrieval alone (the bake-off's choice), keeps BM25 as the fallback, and no longer searches the numpy matrix.

**Architecture:** `HybridRetriever` gains a `fuse` switch (`True` hybrid, `False` dense alone) and opens its dense store in the same background thread that loads the model, because opening Qdrant Cloud is a network call that must not block startup. The backend picks the store from the environment: `QDRANT_URL` set gives `QdrantIndex` (Qdrant Cloud); otherwise dense is off and BM25 serves. A daily GitHub Actions job keeps the free cluster from being suspended.

**Tech stack:** Python 3.12, FastAPI, qdrant-client 1.20 (REST), fastembed bge-small, GitHub Actions, Render free web service.

**Spec:** `docs/superpowers/specs/2026-12-03-vector-store-and-embeddings-design.md` (D17), the bake-off decision in `docs/DECISIONS.md` ("P1e bake-off findings", "Qdrant Cloud check"), and `docs/DEPLOYMENT.md` ("Switching to Qdrant Cloud", steps 4 and 5). Owner's request (2026-12-03): remove the numpy search from serving.

## Global Constraints

- The public demo never uses a paid key. Keys live only in `.env` (git-ignored), Render secrets and GitHub Actions secrets; never printed, logged, committed or put in results.
- `RETRIEVAL` values: `bm25`, `hybrid`, `dense`. The default stays `hybrid` in code so local runs and tests keep working; Render sets `dense`.
- `/health` keeps its shape: `{"status": "ok", "chunks": N, "retrieval": <mode or "bm25">, ...}`; `retrieval` is `dense` when dense alone is serving, `hybrid` when fused, `bm25` with `dense` and `reason` keys when the fallback is active.
- Nothing searches `rag.dense.DenseIndex` in the serving path. The committed vectors are still read for the parity check of point 0 only.
- Order of the rollout: (1) owner adds only `QDRANT_URL` and `QDRANT_API_KEY` on Render (old code ignores them); (2) push, new code defaults to `hybrid` and reads dense from Qdrant; (3) `/health` shows `hybrid`; (4) owner sets `RETRIEVAL=dense` in the dashboard; (5) `/health` shows `dense`. `render.yaml` does not carry `RETRIEVAL` (a blueprint sync onto an existing service is not relied on).
- Eval/deploy parity: CI gates a `served` system built by the same factory as the backend (`HybridRetriever(fuse=False)` with the `MIN_DENSE_SCORE` fallback). CI has no Qdrant secrets, so `served` runs over the numpy `DenseIndex` there; justified by cloud and numpy dense ranking identically on 52 of 52 dev questions.
- Every Qdrant client call has an explicit timeout (`QDRANT_TIMEOUT`, default 5 s), so a hung cluster falls back to BM25 within that bound.

## Review Focus

1. Qdrant Cloud unreachable or suspended at startup: the server starts at once, `/health` says `bm25` with the reason, and answers come from BM25.
2. Qdrant fails on one query after startup: that query is answered by BM25 and the failure is counted in `/health` (already true for hybrid; must hold for dense alone).
3. Dense alone with a question that matches nothing (top cosine below `MIN_DENSE_SCORE`): BM25 hits if any, else `[]` so the pipeline abstains without an LLM call.
4. A question with no searchable words ("how?") in dense mode: `[]`, as in hybrid.
5. Memory on Render's 512 MB: qdrant-client and its dependencies must not push the service over; measure before and after.

---

### Task 1: Dense-alone mode and a background-opened store in `HybridRetriever`

**Files:** Modify `rag/hybrid.py`; Test `tests/test_hybrid.py`.

**Interfaces:**
- Produces: `HybridRetriever(bm25, open_dense: Callable[[], DenseLike] | DenseLike | None, load_embedder, *, fuse: bool = True, candidates=20, rrf_k=60, min_dense_score=MIN_DENSE_SCORE)`. A callable is called inside `load()` (the background thread); a ready store is used as is (existing callers and tests). `status()["retrieval"]` is `"dense"` when `fuse` is False and ready.

- [ ] Write failing tests: `test_dense_mode_returns_semantic_order` (dense hits in cosine order, no RRF), `test_dense_mode_below_threshold_falls_back_to_bm25`, `test_dense_mode_nothing_matches_returns_empty`, `test_dense_mode_query_failure_answers_with_bm25_and_counts`, `test_store_opened_in_background_failure_leaves_bm25` (opener raises `DenseUnavailable`: status `bm25`, reason names it), `test_status_reports_dense_mode`.
- [ ] Run them; expect failures for the missing `fuse` and opener behaviour.
- [ ] Implement. Run `tests/test_hybrid.py`, then the full suite.
- [ ] Commit `feat: dense-alone retrieval mode with a background-opened store`.

### Task 2: Backend serves from Qdrant

**Files:** Modify `rag/config.py` (accept `dense`), `backend/app.py` (`_hybrid` builds the opener), `Dockerfile` (`pip install -c constraints.txt ".[qdrant]"`), `render.yaml` (`RETRIEVAL: dense`; `QDRANT_URL`, `QDRANT_API_KEY` with `sync: false`); Test `tests/test_app_retrieval.py` (new).

**Interfaces:**
- Consumes Task 1. The opener: `lambda: QdrantIndex.open(open_client(settings), chunks, committed_vectors)`. The backend opens a store only when `QDRANT_URL` is set or `QDRANT_PATH` is set explicitly in the environment (`Settings.qdrant_path_explicit`); otherwise the opener raises `DenseUnavailable("QDRANT_URL is not set")`, so the image never creates an empty local folder. `open_client` passes `timeout=settings.qdrant_timeout` to a remote client.
- `RETRIEVAL=bm25` unchanged; `hybrid` and `dense` both use Qdrant; `fuse = settings.retrieval == "hybrid"`.

- [ ] Write failing tests with a local Qdrant folder under `tmp_path` (built, then the builder's client closed before the app opens it, because a local folder allows one client) and a fake embedder: app built with `RETRIEVAL=dense` reports `dense` once loaded and answers from Qdrant; with no Qdrant configured it reports `bm25` and a reason naming `QDRANT_URL`; `RETRIEVAL=nonsense` is refused at settings load.
- [ ] Implement; full suite green. `docker build` is not available locally: check the Dockerfile change by `pip install -c constraints.txt ".[qdrant]"` in a fresh venv in the scratchpad and importing `qdrant_client`.
- [ ] Log retrieval time in milliseconds per query (never the query text), so Render's logs give the server-side latency without spending demo quota.
- [ ] A failed open at startup leaves dense off until the process restarts; Render's 15-minute idle spin-down restarts it. Record this in DEPLOYMENT rather than adding a re-open loop.
- [ ] Measure local memory of the server process (RSS after startup and after 20 queries) with `RETRIEVAL=dense` against Qdrant Cloud, compared with `RETRIEVAL=hybrid` on numpy; record in `docs/DEPLOYMENT.md`.
- [ ] Commit `feat: serve dense retrieval from Qdrant Cloud`.

### Task 3: Served system in the CI gate

**Files:** Modify `evals/run_retrieval.py` (`served` system: `HybridRetriever(bm25, dense_index, embedder, fuse=False, min_dense_score=settings.min_dense_score)`), `.github/workflows/retrieval-check.yml` (`--systems bm25,hybrid,served`, gate `--system served`), `evals/results/baseline.json` (regenerated in its own commit), `README.md` (the "(served)" label moves to dense alone); Test `tests/test_run_retrieval.py`.

- [ ] Failing test: `served` is in `SYSTEMS`, ranks as `dense` for questions above the threshold and as BM25 below it.
- [ ] Implement; regenerate the baseline with `python -m evals.run_retrieval --systems bm25,hybrid,served --split all --out evals/results/baseline.json` and commit it alone as `eval: baseline gains the served (dense alone) system`.
- [ ] Workflow gates `served`; full suite green.

### Task 4: Keep-alive job and docs

**Files:** Create `.github/workflows/qdrant-keepalive.yml`, `rag/qdrant_ping.py`; Test `tests/test_qdrant_ping.py`; Modify `docs/DEPLOYMENT.md`, `docs/TASKS.md`, `docs/DECISIONS.md`, `README.md`, `docs/WORKLOG.md`.

- [ ] `python -m rag.qdrant_ping` reads `QDRANT_URL` and `QDRANT_API_KEY` from the environment, counts points in the served collection and exits 0, or exits 1 with a message that names the host and never the key. Tests with an in-memory client and a client that raises.
- [ ] Workflow: `schedule` daily plus `workflow_dispatch`, `master` only, `pip install -c constraints.txt ".[qdrant]"` (no model download), secrets passed as env, `permissions: contents: read`. DEPLOYMENT notes that GitHub disables scheduled workflows after 60 days without repository activity; re-enabling is manual.
- [ ] Docs: DEPLOYMENT steps 4 and 5 marked done with what was measured; README "How it works" says dense from Qdrant Cloud with BM25 fallback; DECISIONS records the switch; TASKS ticks; WORKLOG entry.
- [ ] Commit `feat: daily Qdrant keep-alive; docs for serving from Qdrant Cloud`.

### Task 5: Rollout and verification

- [ ] Advisor review of the branch (owner's instruction: the advisor reviews, not a reviewer subagent). Fix Critical/Important findings test-first.
- [ ] Read the Render service's region (dashboard, Chrome). If it is far from Seoul, tell the owner the latency cost and the option of recreating the free cluster near Render (a 4-second rebuild); the owner decides.
- [ ] Owner adds Render secrets `QDRANT_URL`, `QDRANT_API_KEY` (not `RETRIEVAL` yet) and GitHub Actions secrets `QDRANT_URL`, `QDRANT_API_KEY`. Claude does not type keys into web pages; it says exactly where they go.
- [ ] Push. Expected: CI green; Render deploys (paths under `rag/`, `backend/`, `Dockerfile`); `/health` shows `"retrieval": "hybrid"` after the model loads (now reading Qdrant). Owner then sets `RETRIEVAL=dense`; `/health` shows `"retrieval": "dense"`; one question through the frontend gets a cited answer; Render memory does not exceed 512 MB (no OOM restart in the events log).
- [ ] Run the keep-alive workflow once by hand (`workflow_dispatch`); expect success.
- [ ] Measure the query latency the server sees (log line or `/health` timing) and record it in DEPLOYMENT.
- [ ] Rollback: if dense alone answers worse, set `RETRIEVAL=hybrid` (still Qdrant). If Qdrant itself fails or memory is exceeded, set `RETRIEVAL=bm25` or revert the commit; BM25 alone is the documented degraded mode.
