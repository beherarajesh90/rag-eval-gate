# P1c: Dense Retrieval and Hybrid Fusion Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** The live chat retrieves with BM25 plus dense embeddings fused by reciprocal rank fusion (RRF), within Render's free 512 MB and 0.1 CPU, and the semantic chunker runs with the real embedding model.

**Architecture:** `rag/embed.py` wraps fastembed's ONNX `BAAI/bge-small-en-v1.5` (384 dimensions, one thread). Corpus vectors are computed offline by `python -m rag.build_vectors` and committed as `data/dense/vectors.npy` plus `data/dense/meta.json`, keyed by the chunk digest and model, because batch embedding is too slow and memory-hungry for Render (D15, `docs/DEPLOYMENT.md` benchmark). At runtime `DenseIndex` searches the vectors with a numpy dot product (1193 vectors need no ANN library). `HybridRetriever` fuses BM25 and dense rankings with RRF. The query model loads in a background thread; until it is ready, or if it fails, the chat answers with BM25 alone and `/health` says so. The model files are downloaded into the Docker image at build time, and the runtime runs offline.

**Tech Stack:** Python 3.12; new runtime dependency `fastembed` 0.9.1 (Apache-2.0), which brings `onnxruntime` (MIT), `tokenizers` and `huggingface_hub` (Apache-2.0), `pillow` and others; model `BAAI/bge-small-en-v1.5` (MIT) from fastembed's `Qdrant/bge-small-en-v1.5-onnx-Q` (67 MB). Linux cp312 wheels for every package were confirmed with `pip download --platform manylinux...` on 2026-12-03.

**Spec:** `docs/superpowers/specs/2026-12-02-rag-eval-gate-design.md` (hybrid retrieval, eval/deploy parity), as amended by D15 (no live reranker; fastembed bge-small; vectors offline; background load with BM25 fallback) and D13 (Render free). Lab use of the embedder: `docs/superpowers/specs/2026-12-02-ingestion-lab-design.md`, "Models in the lab".

**Later plans (not here):** P1d golden v0, retrieval metrics, ablation (BM25 vs dense vs hybrid, chunking strategies, reranker offline), CI and the hash-keyed index artifact; then the Ingestion Lab.

## Global Constraints

- Work only inside the `rag-eval-gate` repo; run `git rev-parse --show-toplevel` before every commit or push.
- Plain Python (D2): no LangChain, LlamaIndex, vector databases or FAISS.
- FastAPI chunks stay byte-identical (`tests/test_fastapi_snapshot.py`, 1193 chunks, digest `837d7f3a...316ad`).
- Model `BAAI/bge-small-en-v1.5` through fastembed 0.9.1, `threads=1`, also `OMP_NUM_THREADS=1` in the image. Corpus vectors come from the same model and fastembed version that embed queries (`docs/DEPLOYMENT.md` constraints).
- Queries are embedded with BGE's retrieval instruction prefix `"Represent this sentence for searching relevant passages: "` (the model card's recommendation for short queries; fastembed's `query_embed` adds no prefix for this model, checked in fastembed 0.9.1 source). Passages are embedded without a prefix, using `rag.bm25.index_text(chunk)` (heading path plus text), the same text BM25 indexes.
- No document embedding at runtime in the chat server; only one query at a time.
- The Docker build downloads the model into `/home/user/app/models`; the runtime sets `HF_HUB_OFFLINE=1` so the server never reaches the network for models.
- Add `fastembed` to `pyproject.toml` and regenerate `constraints.txt` with its documented command (`pip freeze --exclude-editable` in a fresh venv with `.[dev]`). Never pin by hand.
- Tests never download a model. Tests that need the real model are marked `@pytest.mark.model` and run only when `RUN_MODEL_TESTS=1`; register the marker in `pyproject.toml`.
- Never print, log or commit API keys.
- No code pushes before Task 7: pushes touching `rag/**`, `backend/**`, `data/**`, `pyproject.toml`, `constraints.txt` or `Dockerfile` trigger a Render deploy. Docker is not installed locally, so the image build is tested on Render; check its build log in the dashboard.
- Docs and commits in normal prose, with the session's commit trailers.

## Review Focus

1. The embedder cannot load (missing model files offline, ONNX error, any exception): the chat keeps answering with BM25, `/health` reports `"retrieval": "bm25"` with a reason, and nothing crashes. Test in Task 4.
2. `data/dense` out of sync with the chunks (count, digest, model or dimension differs): dense retrieval is disabled with a logged reason, never searched with misaligned rows. Tests in Tasks 2 and 3.
3. A question with no matching words (`"asdf qwer zxcv"`): BM25 returns nothing, and dense must not supply passages below a minimum cosine score, so the pipeline still abstains without calling the LLM (current behavior). Test in Task 4.
4. Requests that arrive while the model is loading get BM25 results at once; they never wait on the load. Test in Task 4.
5. The `project` filter applies before truncation in dense search and in fusion, so a filtered query still gets up to `k` results. Tests in Tasks 3 and 4.
6. The model in the image differs from the one that built the committed vectors (an unpinned download): a parity check at load time turns dense off with a reason instead of ranking in mismatched vector spaces. Test in Task 4.
7. Query embedding raises during a request: that request still gets BM25 results. Test in Task 4.

---

### Task 1: Embedder

**Files:**
- Create: `rag/embed.py`
- Modify: `pyproject.toml` (dependency, `model` marker), `constraints.txt` (regenerated)
- Test: `tests/test_embed.py`

**Interfaces:**
- Produces: `MODEL_NAME = "BAAI/bge-small-en-v1.5"`, `DIM = 384`, `QUERY_INSTRUCTION` (the prefix above).
- Produces: `class Embedder` with `__init__(self, model: Any | None = None, *, cache_dir: str | None = None)`; `model` is anything with fastembed's `passage_embed(list[str])` and `query_embed(list[str])` iterators. When `None`, it constructs `fastembed.TextEmbedding(MODEL_NAME, cache_dir=cache_dir, threads=1)` (import inside `__init__`).
- Produces: `Embedder.embed_documents(texts: list[str]) -> np.ndarray` (float32, shape `(len(texts), DIM)`, rows L2-normalized; `(0, DIM)` for an empty list) and `Embedder.embed_query(text: str) -> np.ndarray` (float32, shape `(DIM,)`, normalized, instruction prefixed). `embed_documents` is a valid `rag.chunkers.Embed`.
- Produces: `python -m rag.embed --download [--cache-dir DIR]`: constructs the model (which downloads it) and prints the cache directory; used by the Dockerfile.

- [ ] **Step 1: Write the failing tests** in `tests/test_embed.py` with a fake model recording its inputs:
  - `test_query_gets_instruction_prefix_and_documents_do_not`.
  - `test_outputs_are_normalized_float32_with_expected_shapes` (fake returns unnormalized vectors; zero vectors stay zero, no `nan`).
  - `test_empty_document_list_returns_empty_matrix`.
  - `@pytest.mark.model test_real_model_similarity_ranks_paraphrase_first`: with the real model, the query "allow requests from another website" is closer to a CORS sentence than to a path-parameter sentence.
- [ ] **Step 2: Run** `.venv/Scripts/python -m pytest tests/test_embed.py -q`. Expected: FAIL (module missing); the model test is skipped.
- [ ] **Step 3: Implement**; add `fastembed` to dependencies and the `model` marker (skip unless `RUN_MODEL_TESTS=1`, via `tests/conftest.py`); install it in `.venv`; regenerate `constraints.txt`.
- [ ] **Step 4: Run** `.venv/Scripts/python -m pytest -q`, then `RUN_MODEL_TESTS=1 .venv/Scripts/python -m pytest -q -m model`. Expected: all pass.
- [ ] **Step 5: Commit** `feat: fastembed bge-small embedder`.

### Task 2: Offline corpus vectors

**Files:**
- Create: `rag/build_vectors.py`
- Modify: `rag/build_chunks.py` (add `chunk_digest`), `tests/test_fastapi_snapshot.py` (import it instead of defining it)
- Create (generated, committed): `data/dense/vectors.npy`, `data/dense/meta.json`
- Test: `tests/test_build_vectors.py`

**Interfaces:**
- Produces: `rag.build_chunks.chunk_digest(chunks: Iterable[Chunk]) -> str` (moved unchanged from the snapshot test).
- Produces: `write_vectors(directory: Path, vectors: np.ndarray, chunks: list[Chunk], model: str, fastembed_version: str) -> None` and `read_meta(directory: Path) -> dict` in `rag/build_vectors.py`. `meta.json` holds `model`, `fastembed`, `dim`, `count`, `chunks_digest`. Vectors are float32, row `i` belongs to chunk `i` of `data/chunks.jsonl`.
- Produces: `python -m rag.build_vectors [--chunks data/chunks.jsonl] [--out data/dense]`, embedding `index_text(chunk)` for every chunk in batches of 32.

- [ ] **Step 1: Write the failing tests:**
  - `test_write_then_read_meta_round_trip` (fake vectors, two chunks).
  - `test_committed_vectors_match_committed_chunks`: `data/dense/meta.json` count and `chunks_digest` equal `data/chunks.jsonl`'s; `vectors.npy` shape is `(1193, 384)`, dtype float32, rows normalized within 1e-3. (Fails until Step 4 builds the artifact.)
  - `@pytest.mark.model test_committed_vectors_match_the_model`: re-embedding the first 3 chunks gives cosine above 0.999 with the committed rows.
- [ ] **Step 2: Run** the tests. Expected: FAIL.
- [ ] **Step 3: Implement**; move `chunk_digest` and confirm the snapshot test still passes.
- [ ] **Step 4: Build the artifact:** `.venv/Scripts/python -m rag.build_vectors`. Expected: about 1.8 MB `vectors.npy`; note the wall time and peak memory for DEPLOYMENT.
- [ ] **Step 5: Run** `.venv/Scripts/python -m pytest -q` and the model tests. Expected: all pass.
- [ ] **Step 6: Commit** `feat: offline corpus vectors keyed by chunk digest`.

### Task 3: Dense index

**Files:**
- Create: `rag/dense.py`
- Test: `tests/test_dense.py`

**Interfaces:**
- Consumes: `read_meta`, `chunk_digest`, `MODEL_NAME`, `DIM`.
- Produces: `class DenseIndex` with `load(directory: Path, chunks: list[Chunk]) -> DenseIndex` (raises `DenseUnavailable(reason)` when files are missing or `model`, `dim`, `count` or `chunks_digest` disagree with the chunks and `MODEL_NAME`/`DIM`) and `search(query_vector: np.ndarray, k: int, project: str | None = None) -> list[Hit]` (cosine via dot product, descending, stable ties by chunk order, project filter before truncation, `rank` 1-based, `score` is the cosine) and `vector(i: int) -> np.ndarray` (row `i`, for the parity check).
- Produces: `class DenseUnavailable(Exception)`.

- [ ] **Step 1: Write the failing tests** with small fake vectors:
  - `test_search_orders_by_cosine_and_ranks_from_one`.
  - `test_project_filter_applies_before_truncation`: with `k=2` and the top 3 hits in another project, 2 hits of the requested project come back.
  - `test_load_rejects_mismatched_artifact` (parametrized: count, digest, model, dim, missing file), each raising `DenseUnavailable` whose message names the field.
- [ ] **Step 2: Run** `.venv/Scripts/python -m pytest tests/test_dense.py -q`. Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** `.venv/Scripts/python -m pytest -q`. Expected: all pass.
- [ ] **Step 5: Commit** `feat: dense index over committed vectors`.

### Task 4: RRF fusion and hybrid retriever

**Files:**
- Create: `rag/fusion.py`, `rag/hybrid.py`
- Modify: `rag/config.py` (settings), `backend/app.py` (`/health`)
- Test: `tests/test_fusion.py`, `tests/test_hybrid.py`, `tests/test_app.py`

**Interfaces:**
- Produces: `rrf(rankings: list[list[Hit]], k: int, rrf_k: int = 60) -> list[Hit]` in `rag/fusion.py`: score `sum(1 / (rrf_k + rank))` per chunk id across rankings; descending score, ties by first appearance (BM25 list first); `rank` renumbered from 1; at most `k`.
- Produces: `class HybridRetriever(bm25: BM25Index, dense: DenseIndex | None, load_embedder: Callable[[], Embedder], *, candidates: int = 20, rrf_k: int = 60, min_dense_score: float = 0.5)` in `rag/hybrid.py` with `start() -> None` (begins the background load in a daemon thread), `__len__`, `status() -> dict` (`{"retrieval": "hybrid"}` once ready; `{"retrieval": "bm25", "dense": "loading" | "off", "reason": str}` otherwise) and `search(query, k, project=None) -> list[Hit]`: BM25 and (when ready) dense with `candidates` each, fused by `rrf`, dense candidates unfiltered. Nonsense gate: when BM25 returns nothing, dense hits are used only if the top dense cosine is at least `min_dense_score`; otherwise `[]`. When the embedder is not ready, failed, or `dense` is `None`, `search` is `BM25Index.search`; if `embed_query` raises during a request, that request returns BM25 results and the error is logged once. A load failure is logged once with its reason.
- Produces: parity check inside the background load: after constructing the `Embedder`, embed `index_text` of chunk 0 with `embed_documents` and compare with `dense.vector(0)`; below 0.99 cosine, dense is off with reason "model output differs from committed vectors".
- Produces: `Settings.retrieval: str = "hybrid"` (`RETRIEVAL`, `"bm25"` turns dense off), `dense_dir = "data/dense"` (`DENSE_DIR`), `model_cache_dir = "models"` (`MODEL_CACHE_DIR`), `min_dense_score = 0.5` (`MIN_DENSE_SCORE`, a float). The `min_dense_score` default is checked in Task 7 against nonsense and real questions.
- Produces: `/health` returns `{"status": "ok", "chunks": n, **index.status()}` when the index has `status`, unchanged otherwise.

- [ ] **Step 1: Write the failing tests:**
  - `tests/test_fusion.py`: `test_rrf_rewards_agreement` (a chunk ranked 2nd in both lists beats one ranked 1st in only one); `test_rrf_ties_keep_first_list_order`; `test_rrf_truncates_and_renumbers`; `test_rrf_with_one_empty_list_is_that_list`.
  - `tests/test_hybrid.py` with a fake embedder and small indexes:
    - `test_falls_back_to_bm25_while_loading`: the load blocks on an event; `search` returns BM25 results immediately; `status()["dense"] == "loading"`.
    - `test_uses_fusion_when_ready`: a paraphrase query with no BM25 hit for chunk X returns X via dense.
    - `test_load_failure_keeps_bm25_and_reports_reason`: `load_embedder` raises `RuntimeError("no model")`; `search` works; `status()` is `{"retrieval": "bm25", "dense": "off", "reason": ...}` naming the error.
    - `test_nonsense_query_returns_nothing`: BM25 empty and the top dense cosine below `min_dense_score` gives `[]`.
    - `test_low_cosine_dense_hits_still_fuse_when_bm25_matches`: BM25 matches; dense candidates below `min_dense_score` still take part in fusion.
    - `test_model_parity_mismatch_turns_dense_off`: the fake embedder returns a vector unlike row 0; `status()` reports `off` with the parity reason, `search` is BM25.
    - `test_query_embedding_error_falls_back_to_bm25`: `embed_query` raises once; that `search` returns the BM25 results.
    - `test_project_filter_passes_through`.
  - `tests/test_app.py`: `test_health_reports_retrieval_status` with a stub index that has `status()`.
- [ ] **Step 2: Run** the new tests. Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** `.venv/Scripts/python -m pytest -q`. Expected: all pass.
- [ ] **Step 5: Commit** `feat: hybrid retrieval with RRF and background model load`.

### Task 5: Serve hybrid retrieval

**Files:**
- Modify: `backend/app.py` (`build_app`), `Dockerfile`, `render.yaml` (env comment only if needed)
- Test: `tests/test_app.py`, `tests/test_ingest.py` (startup import guard)

**Interfaces:**
- Consumes: everything above.
- Produces: `build_app()` builds `HybridRetriever` when `settings.retrieval == "hybrid"`: loads `DenseIndex` from `settings.dense_dir` with the BM25 index's chunks (a `DenseUnavailable` is logged and gives `dense=None`), passes `lambda: Embedder(cache_dir=settings.model_cache_dir)`, and calls `start()`. With `RETRIEVAL=bm25` it serves `BM25Index` as today.
- Produces: Dockerfile copies `data/dense`, runs `python -m rag.embed --download --cache-dir /home/user/app/models` as `user` after install, then sets `ENV HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 MODEL_CACHE_DIR=/home/user/app/models`.

- [ ] **Step 1: Write the failing tests:**
  - `test_build_app_bm25_mode_serves_bm25` and `test_build_app_hybrid_mode_starts_background_load` (monkeypatch `Embedder` with a fake; env with a dummy `GROQ_API_KEY`, `INDEX_DIR` built in `tmp_path`, `DENSE_DIR` with matching fake vectors). Assert `/health` reports `retrieval` and that `build_app` returns before the fake load finishes.
  - Extend `test_chat_startup_does_not_import_loader_libraries` so `fastembed` and `onnxruntime` are not imported by importing `backend.app` (they load only in the background thread).
- [ ] **Step 2: Run** the tests. Expected: FAIL.
- [ ] **Step 3: Implement** `build_app` and the Dockerfile changes.
- [ ] **Step 4: Run** `.venv/Scripts/python -m pytest -q`. Expected: all pass.
- [ ] **Step 5: Local server check, as the image runs:** `python -m rag.embed --download --cache-dir <scratchpad>/models`, then start `uvicorn backend.app:build_app --factory` with `HF_HUB_OFFLINE=1`, `MODEL_CACHE_DIR=<that dir>`, `OMP_NUM_THREADS=1` and the `.env` key loaded (never echo it), poll `/health` until `"retrieval": "hybrid"`, ask one question, and record the process working set before and after the model loads (same Windows API method as `docs/DEPLOYMENT.md`'s P1a check). Expected: under 350 MB.
- [ ] **Step 6: Commit** `feat: serve hybrid retrieval; model baked into the image`.

### Task 6: Semantic chunker with the real model

**Files:**
- Modify: `rag/chunkers.py`, `rag/ingest.py`
- Test: `tests/test_semantic_chunker.py`, `tests/test_ingest.py`

**Interfaces:**
- Produces: `chunk_semantic` raises `ValueError` when the embedder returns a row count different from the number of units (P1b deferred minor, now reachable with a real model).
- Produces: `python -m rag.ingest <file> --strategy semantic` and `--compare --semantic` (adds a semantic row; loads the model, so it is opt-in). `--size`, `--compare` behave as before otherwise.

- [ ] **Step 1: Write the failing tests:**
  - `test_semantic_rejects_wrong_row_count` (too few and too many rows).
  - `test_semantic_span_invariants_on_pdf_and_html` (fake embedder; ordered spans, exact slices, cover every non-whitespace character), the check the P1b review could not run.
  - `test_cli_semantic_strategy_uses_embedder` (monkeypatch `rag.embed.Embedder` with a fake) and `test_cli_compare_semantic_adds_row`.
  - `@pytest.mark.model test_semantic_with_real_model_splits_topics`: two paragraphs on unrelated topics split between them.
- [ ] **Step 2: Run** the tests. Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** `.venv/Scripts/python -m pytest -q` and the model tests. Expected: all pass.
- [ ] **Step 5: Commit** `feat: semantic chunking with the bge-small embedder`.

### Task 7: Real check, docs, deploy

**Files:**
- Modify: `README.md`, `docs/ARCHITECTURE.md`, `docs/DEPLOYMENT.md`, `docs/DECISIONS.md`, `docs/TASKS.md`
- Modify (if Step 1 shows a better value): `rag/config.py` (`min_dense_score`)

- [ ] **Step 1: Retrieval spot check** (anecdotal until the P1d golden set): run 8 paraphrased questions without the docs' keywords (for example "let my API accept calls from a web page on another domain", "do work after the reply is sent") plus the 5 smoke questions and 3 nonsense strings, BM25 against hybrid, top 4 pages each. Record the top dense cosine of every nonsense string and of every real question (the quantity the gate uses); set `min_dense_score` between them if the default does not separate them, with a ledgered ruling. Label the results anecdotal in the docs: the threshold is tuned on these same questions, and P1d measures properly. Add a test that committed chunk ids are unique (fusion keys on them). The smoke questions must still find their pages with hybrid (add a `@pytest.mark.model` hybrid variant of `tests/test_retrieval_smoke.py`).
- [ ] **Step 2: Semantic check:** `python -m rag.ingest <file> --compare --semantic` on the FastAPI "Bigger Applications" page and the arXiv PDF; record the semantic row.
- [ ] **Step 3: Docs.** ARCHITECTURE: retrieval pipeline (BM25 + dense + RRF, no FAISS, background load, fallback, `/health` fields, min score); diagram text updated. DEPLOYMENT: vectors build time and memory, local server memory with the model, image notes. DECISIONS: findings and the `min_dense_score` ruling. TASKS: tick "Dense retrieval ..., RRF fusion"; semantic chunking now runs. README: retrieval step and the spot-check table.
- [ ] **Step 4: Run** `.venv/Scripts/python -m pytest -q` and the model tests. Commit `docs: hybrid retrieval`.
- [ ] **Step 5: Final review** (executing-plans) before the push, so one deploy carries its fixes.
- [ ] **Step 6: Push and verify live:** check `git rev-parse --show-toplevel`; push; in the Render dashboard confirm the build log shows the model download and "Deploy live for <commit>"; while `/health` still says `loading`, time one query to the first byte (`curl -w %{time_starttransfer}`; the `citations` event is the first bytes), which is BM25 alone at 0.1 CPU; poll `/health` until `"retrieval": "hybrid"` (record how long after start); time three queries the same way with hybrid; stream one paraphrased question and one smoke question with citations; record both latencies in DEPLOYMENT, closing its "query latency at 0.1 CPU" item; check Events for out-of-memory restarts over the next 15 minutes.
