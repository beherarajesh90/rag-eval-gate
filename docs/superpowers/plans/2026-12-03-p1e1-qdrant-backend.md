# P1e part 1: Qdrant backend Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Qdrant behind the retriever interface: in-process on the laptop, in tests and in CI, and Qdrant Cloud by setting two environment variables, scored on the golden set against the numpy reference.

**Architecture:** `rag/qdrant_store.py` holds a client factory (local path, `:memory:`, or URL plus API key from `Settings`) and `QdrantIndex`, a drop-in for `DenseIndex` (`search(vector, k, project)`, `chunk(i)`, `vector(i)`, `__len__`) so `HybridRetriever` runs on it unchanged. `QdrantHybrid` does the fusion inside Qdrant (dense prefetch plus `Qdrant/bm25` sparse prefetch, RRF). A build CLI loads the committed chunks and vectors into whichever Qdrant the settings name. `evals.run_retrieval` gains three Qdrant systems. The live service is unchanged.

**Tech Stack:** qdrant-client 1.20.0 (optional extra `qdrant`), fastembed 0.9.1 (`Qdrant/bm25` sparse model), numpy. Spikes on 2026-12-03 (qdrant-client 1.20.0, local path mode): sparse IDF modifier, `RrfQuery(Rrf(k))`, filtered prefetch, `query_batch_points`, filter delete and empty sparse queries all work; payload indexes are ignored with a warning; ties come back in reverse id order; a second client on the same path raises `RuntimeError`.

**Spec:** `docs/superpowers/specs/2026-12-03-vector-store-and-embeddings-design.md` (D17). Part 2 (the model bake-off) is a separate plan.

## Global Constraints

- The live service does not change in P1e: the Dockerfile keeps `pip install -c constraints.txt .` without the `qdrant` extra, and the backend keeps numpy `DenseIndex`.
- Tests and CI need no network beyond model downloads, no Docker, no API key: they use `QdrantClient(":memory:")`.
- `QDRANT_API_KEY` lives only in the environment or platform secrets. It is never printed, logged, written to results, or shown in `repr(Settings)`; no CLI flag takes it.
- One collection per corpus build, named `fastapi-<first 12 hex of chunk_digest>`; one named dense vector `bge-small` (384, cosine) and one named sparse vector `bm25` (IDF modifier). Point id = chunk index in `data/chunks.jsonl`. Payload = every `Chunk` field.
- A query is embedded by the same model and runtime as the corpus (spec Constraints); dense vectors come from the committed `data/dense/vectors.npy` through `DenseIndex.load`, never re-embedded.
- Qdrant's RRF ranks from 0: `RrfQuery(rrf=Rrf(k=rrf_k + 1))` equals `rag.fusion.rrf(..., rrf_k)` (spike 2026-12-03, qdrant-client 1.20.0 local mode).
- The nonsense gate reads the dense top cosine, never the fused score (spec Constraints), and behaves as `HybridRetriever` does: no searchable words returns `[]` at once; words that match nothing lexically return `[]` only when the dense top cosine is below `min_dense_score`.
- Parity (spec Constraints, every runtime): `open` refuses a collection whose point 0 differs from committed row 0 (cosine below `rag.hybrid.PARITY_MIN`), and `QdrantHybrid` refuses to serve until the query embedder reproduces point 0 the same way.
- Benchmark points have ids `0..n-1` (chunk index); upload points get `uuid5(NAMESPACE_URL, chunk.id)` ids so they never collide. Counts and parity checks consider only the benchmark project's points.
- Local path mode holds a single-process file lock. Tests never open the default `.qdrant/`: they use `:memory:` or `tmp_path`. CLIs close the clients they open (never an injected one). A second opener gets qdrant-client's `RuntimeError` ("Storage folder <path> is already accessed by another instance of Qdrant client"), and the CLIs print it as one line, without a traceback.
- Pin `qdrant-client==1.20.0` in `constraints.txt`; record model ids and client version in eval output.

## Review Focus

1. Qdrant Cloud down or the collection missing at open: `QdrantIndex.open` raises `DenseUnavailable` naming the collection and target (never the key), so `HybridRetriever` falls back to BM25 as it does for missing vectors. Test in Task 2.
2. A collection built from older chunks (digest changed, or a partial upload with fewer points): open refuses it by name and count. Test in Task 2.
3. Equal scores: Qdrant returns ties in a different order from numpy (spike: reverse id order). Parity tests compare ranks only where neighbors' scores differ by more than 1e-6. Tests in Tasks 2 and 4.
4. A question with no searchable words ("how?") through `QdrantHybrid`: empty sparse query, dense top cosine below the gate, returns `[]`, same as `HybridRetriever`. Test in Task 3.
5. Running the build twice, or with `--recreate` against a live collection: the second plain run is a no-op that says the collection exists; `--recreate` replaces it. Test in Task 4.
6. The local store already open in another process (a running runner, a notebook): the build command prints the path and "already accessed" in one line and exits 1. Test in Task 4.

---

### Task 1: Dependency, settings and client factory

**Files:**
- Modify: `pyproject.toml` (extra `qdrant = ["qdrant-client"]`; `dev` gains `qdrant-client`), `constraints.txt` (`qdrant-client==1.20.0` and whatever pip resolves for it, pinned), `.gitignore` (`.qdrant/`), `rag/config.py`
- Create: `rag/qdrant_store.py`
- Test: `tests/test_qdrant_store.py`, addition to `tests/test_config.py`

**Interfaces:**
- Produces:
  - `Settings` fields `qdrant_url: str = ""`, `qdrant_api_key: str = field(default="", repr=False)`, `qdrant_path: str = ".qdrant"`; `from_env` reads `QDRANT_URL`, `QDRANT_API_KEY`, `QDRANT_PATH`.
  - `open_client(settings) -> QdrantClient`: URL set: `QdrantClient(url=..., api_key=... or None)`; else `QdrantClient(path=settings.qdrant_path)`; `qdrant_path == ":memory:"` gives `QdrantClient(":memory:")`. Missing package: `RuntimeError("qdrant-client is not installed: pip install -c constraints.txt -e \".[qdrant]\"")`.
  - `describe_target(settings) -> str`: `"Qdrant Cloud <host>"` or `"local <path>"`; never contains the key.

- [ ] **Step 1: Write failing tests**: `from_env` reads the three variables; `"secret" not in repr(Settings(qdrant_api_key="secret"))`; `open_client` with a URL calls a monkeypatched `QdrantClient` with `url` and `api_key`; with the default it opens a local path under `tmp_path`; `:memory:` works; `describe_target` with URL `https://abc.cloud.qdrant.io:6333` and key `secret` returns text containing `abc.cloud.qdrant.io` and not `secret`.
- [ ] **Step 2: Run** `.venv/Scripts/python -m pytest tests/test_qdrant_store.py tests/test_config.py -q`. Expected: import errors.
- [ ] **Step 3: Install and implement.** `.venv/Scripts/pip install -c constraints.txt -e ".[dev]"` after the pyproject and constraints changes.
- [ ] **Step 4: Run** the test files and the full suite. Expected: all pass. Then `docker build` is not available on this laptop: instead confirm `pip install -c constraints.txt .` in a fresh scratch venv does not install `qdrant_client` (live image unchanged), and ledger it.
- [ ] **Step 5: Commit** `feat: qdrant settings and client factory`.

### Task 2: QdrantIndex, a drop-in for DenseIndex

**Files:**
- Modify: `rag/qdrant_store.py`
- Test: `tests/test_qdrant_store.py`

**Interfaces:**
- Consumes: Task 1 `open_client`; `rag.dense.DenseUnavailable`; `rag.build_chunks.chunk_digest`; `rag.embed.DIM`, `MODEL_NAME`.
- Produces:
  - `collection_name(chunks) -> str` (`"fastapi-" + chunk_digest(chunks)[:12]`); `DENSE = "bge-small"`, `SPARSE = "bm25"`.
  - `QdrantIndex.build(client, chunks, vectors, *, sparse=None, recreate=False) -> QdrantIndex`: creates the collection (dense `VectorParams(DIM, COSINE)`; sparse `SparseVectorParams(modifier=Modifier.IDF)`), creates a keyword payload index on `project` only when the client is remote (local mode ignores it and warns), upserts in batches of 256 with ids `0..n-1`. `sparse` is `list[SparseVector] | None` (Task 3 fills it). Existing collection without `recreate`: `FileExistsError` naming it.
  - `QdrantIndex.open(client, chunks, vectors) -> QdrantIndex`: `DenseUnavailable` when the collection is missing, the number of points whose `project` equals the chunks' project differs from `len(chunks)`, point 0's dense vector has cosine below `PARITY_MIN` with `vectors[0]`, or the client call fails (message: collection name and the exception type, no settings).
  - `search(query_vector, k, project=None) -> list[Hit]` (filter applied inside Qdrant before the limit; hits rebuilt from payload; ranks from 1); `chunk(i)`, `vector(i)` (retrieve point `i` with vectors), `__len__`.
  - `upsert(chunks, vectors, sparse=None)` for uploads (ids `uuid5(NAMESPACE_URL, chunk.id)`) and `delete_project(project) -> None` (filter delete).

- [ ] **Step 1: Write failing tests** on `:memory:` with 6 fake chunks over two projects and hand-made unit vectors: search equals `DenseIndex.search` on the same data (ids and scores within 1e-6, ranks compared only where neighbors differ by more than 1e-6); `project="b"` returns only b chunks and still `k` of them when b has `k`; `chunk(3) == chunks[3]` (heading_path a tuple again); `vector(3)` equals row 3 within 1e-6; `open` on a missing collection raises `DenseUnavailable` matching the collection name; `open` with one chunk more than stored raises `DenseUnavailable` matching `count`; a second `build` raises `FileExistsError`, and `recreate=True` succeeds; `delete_project("b")` leaves only a-chunks; upserting two chunks with project `u1` leaves `open` working, `search(..., project="a")` excludes them, and `delete_project("u1")` restores the original count; a collection built with row 0 perturbed (cosine below 0.99 with the committed row) is refused by `open` with a message matching `parity`; `HybridRetriever(bm25, QdrantIndex, ...)` with the fake embedder from `tests/test_hybrid.py` returns the same chunk ids as with `DenseIndex` for its three test queries.
- [ ] **Step 2: Run** `.venv/Scripts/python -m pytest tests/test_qdrant_store.py -q`. Expected: failures for the missing class.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** the test file and the full suite. Expected: all pass.
- [ ] **Step 5: Commit** `feat: QdrantIndex behind the dense retriever interface`.

### Task 3: Sparse vectors and fusion inside Qdrant

**Files:**
- Create: `rag/sparse.py`
- Modify: `rag/qdrant_store.py`
- Test: `tests/test_sparse.py`, `tests/test_qdrant_store.py`

**Interfaces:**
- Consumes: Task 2 `QdrantIndex`, `DENSE`, `SPARSE`; `rag.bm25.index_text`, `tokenize_query`; `rag.config.MIN_DENSE_SCORE`.
- Produces:
  - `SparseEmbedder(model=None, *, cache_dir=None, threads=1)` over fastembed `SparseTextEmbedding("Qdrant/bm25")`: `embed_documents(texts) -> list[SparseVector]`, `embed_query(text) -> SparseVector` (fastembed's `query_embed`, which skips term frequency for BM25). `SPARSE_MODEL = "Qdrant/bm25"`.
  - `QdrantHybrid(index, dense_embedder, sparse_embedder, *, candidates=20, rrf_k=60, min_dense_score=MIN_DENSE_SCORE)` with `search(query, k, project=None) -> list[Hit]`: returns `[]` at once when `tokenize_query(query)` is empty; otherwise one `query_batch_points` call holding (a) dense prefetch plus sparse prefetch, each `limit=max(k, candidates)` and filtered by project, fused with `RrfQuery(rrf=Rrf(k=rrf_k + 1))`, `limit=k`; (b) dense alone, `limit=1`; (c) sparse alone, `limit=1`. Returns `[]` when (c) is empty and (b)'s top cosine is below `min_dense_score` (or absent). `load()` embeds `index_text(index.chunk(0))` and requires cosine at least `PARITY_MIN` with `index.vector(0)`; until it passes, `search` raises `RuntimeError("qdrant hybrid not loaded")`. `status()` returns `{"retrieval": "qdrant-hybrid"}` once loaded.

- [ ] **Step 1: Write failing tests**: `SparseEmbedder` with a fake model returns `SparseVector`s with int indices and float values, and the query path calls `query_embed`; on `:memory:` with the Task 2 fake data plus fake sparse vectors, `QdrantHybrid.search` returns the same ids and the same scores (within 1e-9) as `rag.fusion.rrf([bm25-like sparse ranking, dense ranking], k, 60)` computed from the two prefetch results, on data without ties; `"how?"` returns `[]` even when the dense top cosine is 0.9; a tokenized query matching no sparse term returns `[]` at dense 0.5 and hits at dense 0.9; `search` before `load()` raises, and `load()` with an embedder that does not reproduce point 0 leaves it unloaded; `project` filter holds for fused results. One `@pytest.mark.model` test: the real `Qdrant/bm25` gives a nonempty vector for "CORS middleware" and an empty one for "?".
- [ ] **Step 2: Run** `.venv/Scripts/python -m pytest tests/test_sparse.py tests/test_qdrant_store.py -q`. Expected: failures for the missing names.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** the test files, the full suite, and `RUN_MODEL_TESTS=1 .venv/Scripts/python -m pytest -q -m model`. Expected: all pass.
- [ ] **Step 5: Commit** `feat: sparse bm25 vectors and RRF fusion inside Qdrant`.

### Task 4: Build CLI and Qdrant rows in the retrieval runner

**Files:**
- Create: `rag/qdrant_index.py`
- Modify: `evals/run_retrieval.py`, `README.md` (Run locally: two commands)
- Test: `tests/test_qdrant_index.py`, addition to `tests/test_run_retrieval.py`

**Interfaces:**
- Consumes: Tasks 1-3; `rag.build_chunks.read_chunks`; `rag.dense.DenseIndex.load`.
- Produces:
  - `python -m rag.qdrant_index [--recreate]`: reads `Settings.from_env()`, chunks and committed vectors, embeds sparse vectors with `SparseEmbedder` (all threads), builds the collection, prints `"<collection>: <n> points in <describe_target>"`. Existing collection without `--recreate`: prints that it exists and exits 0 without writing. A locked local store: prints the `RuntimeError` message in one line and exits 1. `main(argv, *, client=None, sparse_embedder=None) -> int` (injection for tests; closes only a client it opened).
  - `served_systems` accepts `qdrant-dense` (`DenseRetriever` over `QdrantIndex`), `qdrant-ours` (`HybridRetriever` over BM25 and `QdrantIndex`, loaded synchronously), `qdrant-hybrid` (`QdrantHybrid`). They open the collection from `open_client(settings)` and raise with the build command in the message when it is missing. The results JSON `settings` gains `qdrant_client` version and `sparse_model`.

- [ ] **Step 1: Write failing tests**: `main([], client=QdrantClient(":memory:"), sparse_embedder=fake)` on the committed `data/chunks.jsonl` and `data/dense` builds 1,193 points and prints the collection name; a second call prints "exists" and leaves the count unchanged; `--recreate` rebuilds; with `QDRANT_PATH` set to a `tmp_path` folder already opened by another client, `main([])` returns 1 and prints "already accessed" without a traceback. Parity on the committed vectors (no model): for 50 chunk rows used as queries, `QdrantIndex.search(row, 10)` equals `DenseIndex.search(row, 10)` by Review Focus 3's rule. `served_systems(Settings(qdrant_path=":memory:"), ["qdrant-dense"])` with a missing collection raises a message containing `python -m rag.qdrant_index`.
- [ ] **Step 2: Run** `.venv/Scripts/python -m pytest tests/test_qdrant_index.py tests/test_run_retrieval.py -q`. Expected: failures.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** the test files and the full suite. Expected: all pass. Then the real build: `.venv/Scripts/python -m rag.qdrant_index` (local `.qdrant/`); ledger its wall time and the folder size.
- [ ] **Step 5: Commit** `feat: qdrant build command and qdrant rows in the retrieval runner`.

### Task 5: Measure, document, review, push

- [ ] **Step 1: Measure on dev.** `.venv/Scripts/python -m evals.run_retrieval --systems dense,hybrid,qdrant-dense,qdrant-ours,qdrant-hybrid --split dev --out evals/results/qdrant-dev.json`. Expected: `qdrant-dense` equals `dense` and `qdrant-ours` equals `hybrid` per question (any difference is a tie-order finding to explain, by question id). `qdrant-hybrid` (Qdrant BM25 plus Qdrant fusion) against `hybrid` (bm25s plus our RRF): paired deltas with intervals; a difference is a finding (spec: "Qdrant fusion" against "our fusion"). Also record p50/p95 query latency per Qdrant system over the dev questions (laptop, one thread), labelled "in-process local mode (exact search)": it says nothing about Qdrant Cloud, where network round trips dominate, and must not feed the hosting decision.
- [ ] **Step 2: Docs.** `docs/DECISIONS.md`: "P1e Qdrant backend findings" (parity, fusion comparison with intervals, latency, the RRF off-by-one, local mode ignores payload indexes and warns). `docs/DEPLOYMENT.md`: "Switching to Qdrant Cloud" (owner creates the free cluster; set `QDRANT_URL` and `QDRANT_API_KEY` locally; run `python -m rag.qdrant_index`; on Render set both as secrets and install the `qdrant` extra, which is the hosting plan's change, not this one; keep-alive workflow comes with hosting). `docs/TASKS.md`: tick the Qdrant backend row. README "Run locally": `pip install -c constraints.txt -e ".[dev]"` already includes Qdrant; `python -m rag.qdrant_index` then `python -m evals.run_retrieval --systems qdrant-hybrid`.
- [ ] **Step 3: Final review** (opus reviewer, whole branch), fixes red first. Push to `master` after `git rev-parse --show-toplevel`; the retrieval check must stay green (it does not run the Qdrant rows; the unit tests do, in-process). Confirm Render still reports `"retrieval": "hybrid"` after its redeploy.
