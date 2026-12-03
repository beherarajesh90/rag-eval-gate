# P1e part 2: Embedding bake-off Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Pick the dense model, sparse model, fusion and second-stage reranker by a staged bake-off on golden v0 dev, with paired bootstrap intervals, and confirm the chosen pipeline once on test.

**Architecture:** Each candidate model sits behind one small adapter per runtime (fastembed CPU, Ollama GPU, OpenAI-compatible HTTP). Corpus and query vectors go through the sqlite embedding cache, keyed by runtime, model and role. All candidates load as named vectors into one in-memory Qdrant collection. `evals/bakeoff.py` runs four stages (dense, sparse, fusion, rerank), scores each row with the existing `evaluate()`, picks each stage's winner with the D17 rule (`evals/select.py`), and writes one results JSON. The live service does not change.

**Tech Stack:** Python 3.12, fastembed 0.9.1, qdrant-client 1.20.0 (in-process), httpx (dev extra), Ollama 0.34.4 on the laptop, numpy.

**Spec:** `docs/superpowers/specs/2026-12-03-vector-store-and-embeddings-design.md` (D17). The P1e part 1 plan (`2026-12-03-p1e1-qdrant-backend.md`) and `docs/DECISIONS.md` "P1e Qdrant backend findings" give the store's measured behavior.

## Global Constraints

- The live service is unchanged. Do not modify `backend/`, `Dockerfile`, `render.yaml`, `rag/embed.py`, `rag/hybrid.py`, `rag/dense.py`, or `data/`. All bake-off code lives in `evals/`. Nothing under `rag/` changes, so the push does not redeploy Render.
- Models are chosen on the dev split. The test split runs once, on the chosen pipeline only (`--confirm`), and that is the published number.
- "Better" means the paired bootstrap interval of the difference excludes 0 (`evals.metrics.stats.paired_delta`, 2,000 resamples, seed 0), not non-overlapping per-model intervals.
- Primary metric: recall@4 on answerable questions. MRR@10, nDCG@10 and multi-hop all-gold@10 are reported alongside.
- When candidates cannot be separated, the cheaper one to serve wins. Tier order: local CPU (0) < local GPU (1) < free hosted (2) < paid (3), then smaller model size.
- Every report names two results: the quality winner, and the best model that serves on one CPU (tier 0 only).
- The public demo never uses a paid key. `OPENAI_API_KEY` and `OPENROUTER_API_KEY` come only from the environment or `--env-file`. They are never printed, logged, put in results, in `repr`, or in exception messages, and no CLI flag takes them. A missing key makes that row "not run", not an error.
- The cache stays in `.cache/embeddings.sqlite` (git-ignored). The key is `"<runtime>:<model_id>:<role>"`, with role `doc` or `query`; prefixes are part of the cached text. Only results JSON is committed, never bake-off vectors.
- A model that fails to load in its stated runtime is dropped ("not run" with the reason), not moved to another runtime.
- Parity carries over to every runtime. Before scoring a candidate, re-embed chunk 0 without the cache. Its cosine with the cached vector must be at least `rag.hybrid.PARITY_MIN` (0.99), or the row is "not run: parity".
- Bake-off retrievers apply no nonsense gate (`min_dense_score=-1.0`). The 0.64 gate is tuned for bge-small. The report gives each dense candidate's top-cosine spread on answerable and unanswerable questions, for the gate retune in the hosting phase.
- Tests use no network, no Ollama, no model download and no `.qdrant/`: use fakes, `httpx.MockTransport`, and `:memory:`. Real-model tests carry `@pytest.mark.model`.
- Paid-row guard: `OpenAICompatDense` refuses to send once its lifetime input exceeds 2,000,000 estimated tokens (characters / 4).
- Run `git rev-parse --show-toplevel` before every commit or push; it must print `D:/cheat sheets/AI/projects/RAG/rag-eval-gate`. Commits end with the session trailers. No push until Task 7.

## Review Focus

1. A cached vector from an older build under the same model tag (for example, an Ollama re-pull changes the weights): parity refuses the row instead of scoring stale vectors. Test in Task 2.
2. A free hosted endpoint returns 429 or 5xx partway through the corpus: the adapter retries with backoff, and batches already done stay cached, so a rerun resumes. Tests in Tasks 1 and 2.
3. A key leaking through an HTTP error, `repr`, or the results JSON. Tests in Tasks 1 and 5.
4. A runtime returns a different dimension than the registry says (for example, Ollama truncation): a `ValueError` names the candidate and both dimensions, and the row is "not run". Test in Task 2.
5. A question for which a sparse model produces no terms ("how?"), or a retriever that returns fewer than k hits: scored as misses, with no crash. Test in Task 5.

---

### Task 1: Embedding runtimes

**Files:**
- Create: `evals/embedders.py`
- Test: `tests/test_embedders.py`

**Interfaces:**
- Produces:
  - `EmbedderUnavailable(Exception)`.
  - `FastembedDense(model_id: str, *, query_prefix: str = "", doc_prefix: str = "", threads: int | None = 1, cache_dir: str | None = None, model: Any = None)`.
  - `OllamaDense(model: str, *, query_prefix="", doc_prefix="", base_url="http://localhost:11434", transport=None)` with `probe() -> dict[str, str]`, which returns `{"ollama": version, "digest": digest}`.
  - `OpenAICompatDense(model: str, *, base_url: str, key_env: str, query_prefix="", doc_prefix="", transport=None, sleep=time.sleep, max_tokens: int = 2_000_000)`.
  - Every adapter has `embed_documents(texts: list[str]) -> np.ndarray` (n × dim, float32, L2-normalized) and `embed_query(text: str) -> np.ndarray` (dim,).
  - `FastembedSparse(model_id: str, *, cache_dir=None, threads: int | None = 1, model=None)` with `embed_documents(texts) -> list[SparseVector]` and `embed_query(text) -> SparseVector`, converted as in `rag.sparse`. IDF is a collection setting (Task 4), not an embedder setting.

- [ ] **Step 1: Write the failing tests.**
  - `test_fastembed_adds_prefixes_and_normalizes`: a fake model records the texts passed to `embed`. The fake returns unnormalized rows.
    - `FastembedDense("m", query_prefix="q: ", doc_prefix="d: ", model=fake)`.
    - The fake sees `["d: a", "d: b"]` and then `["q: x"]`.
    - Every returned row has norm 1 within 1e-6.
    - Fastembed's `embed` is used for both roles, so fastembed's own query handling never adds a second prefix.
  - `test_ollama_posts_embed_and_normalizes`: the MockTransport asserts `POST /api/embed` with body `{"model": "m", "input": ["d: a"]}` and returns `{"embeddings": [[3, 4]]}`. Expect `[0.6, 0.8]`.
  - `test_ollama_down_is_unavailable`: the transport raises `httpx.ConnectError`, so `probe()` raises `EmbedderUnavailable` whose message contains `localhost:11434`.
  - `test_ollama_model_missing_names_pull`: `/api/tags` lists other models only, so `probe()` raises `EmbedderUnavailable` containing `ollama pull m`.
  - `test_hosted_without_key_is_unavailable`: with `monkeypatch.delenv("OPENROUTER_API_KEY")`, constructing raises `EmbedderUnavailable("OPENROUTER_API_KEY is not set")`.
  - `test_hosted_key_never_leaks`: set the env key to `sk-test-SECRET` and have the transport return 401.
    - `embed_query` raises `RuntimeError`.
    - `"SECRET"` is not in `str(exc)`, `repr(exc)` or `repr(adapter)`.
    - The transport sees the header `Authorization: Bearer sk-test-SECRET`.
  - `test_hosted_retries_then_orders_by_index`: the transport answers 429, then 503, then 200 with `data` out of order (`index` 1 before 0).
    - Rows come back in input order.
    - `sleep` was called twice with increasing delays.
    - After 5 failures it raises `RuntimeError` naming the status.
  - `test_hosted_token_guard`: with `max_tokens=10`, embedding 100 characters raises `RuntimeError` mentioning the limit, before any request is sent.
  - `test_fastembed_sparse_converts_to_lists`: a fake model returns numpy indices and values. Results have `.indices` as `list[int]` and `.values` as `list[float]`. Documents go through `embed`, queries through `query_embed`.
- [ ] **Step 2: Run** `.venv/Scripts/python -m pytest tests/test_embedders.py -q`. **Expected:** collection error, `evals.embedders` missing.
- [ ] **Step 3: Implement.**
  - HTTP adapters use one `httpx.Client(timeout=60, transport=transport)` and send batches of 32 texts.
  - `OpenAICompatDense` POSTs `{base_url}/embeddings` with `{"model", "input"}`.
  - It retries 429 and 5xx up to 5 times, sleeping `2 ** attempt` seconds.
  - It raises `RuntimeError(f"{model}: HTTP {status}")`, never including the response's request.
  - It reads the key once in `__init__` into a private attribute and defines `__repr__` as `OpenAICompatDense(model=..., base_url=...)`.
- [ ] **Step 4: Run** the Step 2 command. **Expected:** all pass. Then run the full suite: `.venv/Scripts/python -m pytest -q`. **Expected:** green.
- [ ] **Step 5: Commit** `feat: embedding runtimes for the bake-off (fastembed, Ollama, OpenAI-compatible)`.

### Task 2: Candidate registry and cached corpus embedding

**Files:**
- Create: `evals/candidates.py`
- Test: `tests/test_candidates.py`

**Interfaces:**
- Consumes: Task 1 adapters; `evals.embed_cache.EmbeddingCache(path, model)`; `rag.hybrid.PARITY_MIN`; `rag.embed.QUERY_INSTRUCTION`.
- Produces:
  - `@dataclass(frozen=True) DenseCandidate(name, runtime, model_id, dim, tier, size_gb, query_prefix="", doc_prefix="")`.
    - `runtime` is one of `fastembed`, `ollama`, `openrouter`, `openai`.
    - `.cache_key(role: str) -> str`.
    - `.embedder(*, threads: int | None = 1, cache_dir: str | None = None, transport=None)`.
  - `@dataclass(frozen=True) SparseCandidate(name, model_id, idf: bool, size_gb)`. `model_id == "bm25s"` means the existing `BM25Index`.
  - `DENSE`, `SPARSE`: registry tuples.
  - `RERANKERS`: `{"colbert": "answerdotai/answerai-colbert-small-v1", "cross-encoder": "BAAI/bge-reranker-v2-m3-int8"}`.
  - `class CandidateFailed(Exception)`.
  - `embed_cached(candidate, embedder, texts: list[str], role: str, cache_path: Path) -> np.ndarray`. It raises `CandidateFailed` on a dimension mismatch.
  - `check_parity(candidate, embedder, text: str, cached: np.ndarray) -> float`. It raises `CandidateFailed("parity ...")` below `PARITY_MIN`.
  - `describe(candidate, embedder) -> dict[str, str]`. It returns the runtime version: `fastembed.__version__`; Ollama's version and digest from `probe()`; or `"hosted"`.

Registry values. The query prefix for all three Qwen rows is `QWEN_QUERY = "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: "`.

| name | runtime | model_id | dim | tier | size_gb | query_prefix | doc_prefix |
|---|---|---|---|---|---|---|---|
| bge-small | fastembed | BAAI/bge-small-en-v1.5 | 384 | 0 | 0.067 | `QUERY_INSTRUCTION` | |
| granite-small-r2 | fastembed | ibm-granite/granite-embedding-small-english-r2 | 384 | 0 | 0.18 | | |
| nomic-v1.5 | fastembed | nomic-ai/nomic-embed-text-v1.5 | 768 | 0 | 0.52 | `search_query: ` | `search_document: ` |
| qwen3-0.6b | fastembed | Qwen/Qwen3-Embedding-0.6B | 1024 | 0 | 2.38 | `QWEN_QUERY` | |
| qwen3-0.6b-ollama | ollama | qwen3-embedding:0.6b | 1024 | 1 | 0.64 | `QWEN_QUERY` | |
| embeddinggemma | ollama | embeddinggemma | 768 | 1 | 0.62 | `task: search result \| query: ` | `title: none \| text: ` |
| qwen3-4b | ollama | qwen3-embedding:4b | 2560 | 1 | 2.5 | `QWEN_QUERY` | |
| nemotron-1b | openrouter | nvidia/nemotron-3.5-embed-1b:free | 2048 | 2 | 0 | | |
| openai-3-small | openai | text-embedding-3-small | 1536 | 3 | 0 | | |

Sparse candidates: `bm25s` (bm25s, idf False, size 0), `qdrant-bm25` (Qdrant/bm25, idf True, 0.01), `splade-pp` (prithivida/Splade_PP_en_v1, idf False, 0.53), `minicoil` (Qdrant/minicoil-v1, idf True, 0.09).

Base URLs: OpenRouter `https://openrouter.ai/api/v1` with key env `OPENROUTER_API_KEY`; OpenAI `https://api.openai.com/v1` with `OPENAI_API_KEY`.

During Task 7 the executor checks each prefix against its model card, and the OpenRouter model id against OpenRouter's public model list. Any change is ledgered as a ruling.

- [ ] **Step 1: Write the failing tests.**
  - `test_registry_is_consistent`: names are unique; tiers are within 0..3; bge-small's `query_prefix == QUERY_INSTRUCTION`; the two Qwen 0.6B rows share prefix and dim; every sparse `idf` matches the table.
  - `test_cache_keys_separate_runtime_model_and_role`: the `doc` and `query` keys differ, and `qwen3-0.6b` and `qwen3-0.6b-ollama` keys differ.
  - `test_embed_cached_calls_the_model_once`: a counting fake embedder over `tmp_path` cache. The second call makes 0 model calls and returns equal arrays.
  - `test_partial_progress_survives_a_failure`: the fake raises on the third batch of 64. A rerun calls the model only for the texts not yet cached.
  - `test_dimension_mismatch_fails_the_candidate`: the fake returns 3-dim rows for a 4-dim candidate. `CandidateFailed` names the candidate, 3 and 4.
  - `test_parity_refuses_drift`: a cached row orthogonal to a fresh embedding raises `CandidateFailed` containing `parity`. An identical row returns a value at least 0.99.
- [ ] **Step 2: Run** `.venv/Scripts/python -m pytest tests/test_candidates.py -q`. **Expected:** collection error.
- [ ] **Step 3: Implement.** `embed_cached` opens `EmbeddingCache(cache_path, candidate.cache_key(role))`, applies `embed_documents` per batch for `doc`, and `embed_query` row by row for `query`, then checks `shape[1] == candidate.dim`.
- [ ] **Step 4: Run** the Step 2 command and the full suite. **Expected:** green.
- [ ] **Step 5: Commit** `feat: bake-off candidate registry with cached, parity-checked embeddings`.

### Task 3: Selection rule

**Files:**
- Create: `evals/select.py`
- Test: `tests/test_select.py`

**Interfaces:**
- Consumes: `paired_delta(a, b)`, which returns the mean of b − a with its interval.
- Produces: `select(scores: dict[str, list[float]], cost: dict[str, tuple]) -> dict`. It returns:
  - `"winner"`: the name;
  - `"survivors"`: sorted names;
  - `"beaten_by"`: name → list of names significantly better;
  - `"vs_winner"`: name → `[mean, low, high]` of name minus winner.

  The rule:
  1. A candidate is beaten when some other candidate's `paired_delta(self, other)` has low > 0.
  2. The survivors are the candidates nobody beats.
  3. The winner is `min(survivors, key=(cost[name], -mean(scores[name])))`.

- [ ] **Step 1: Write the failing tests.**
  - `test_cheapest_wins_a_tie`: two identical score lists with cost (0,) and (1,); the cost-0 one wins.
  - `test_significantly_better_expensive_model_wins`: 40 questions where B is 1 on 30 and A is 1 on 5; B wins even at cost (3,).
  - `test_equal_cost_tie_goes_to_higher_mean`.
  - `test_beaten_candidate_is_excluded_even_if_cheapest`.
  - `test_single_candidate_wins`.
  - `test_lengths_must_match`: raises `ValueError`.
- [ ] **Step 2: Run** `.venv/Scripts/python -m pytest tests/test_select.py -q`. **Expected:** collection error.
- [ ] **Step 3: Implement** in about 25 lines.
- [ ] **Step 4: Run** the Step 2 command and the full suite. **Expected:** green.
- [ ] **Step 5: Commit** `feat: D17 selection rule (paired bootstrap, cheapest survivor wins)`.

### Task 4: Bake-off store

**Files:**
- Create: `evals/bakeoff_store.py`
- Test: `tests/test_bakeoff_store.py`

**Interfaces:**
- Consumes:
  - from `rag.qdrant_store`: `_chunk`, `Hit`, and the RRF convention (sparse prefetch first, `Rrf(k=rrf_k + 1)`);
  - `rag.fusion.rrf` (tests only).
- Produces: `BakeoffStore.build(chunks, *, dense: dict[str, np.ndarray], sparse: dict[str, tuple[list, bool]] | None = None, colbert: dict[str, list[np.ndarray]] | None = None, client=None) -> BakeoffStore`. Its methods:
  - `.dense(name, qvec, k) -> list[Hit]`.
  - `.sparse(name, qsparse, k) -> list[Hit]`.
  - `.fused(dense_name, qvec, sparse_name, qsparse, k, *, candidates=20, rrf_k=60) -> list[Hit]`.
  - `.reranked(colbert_name, qmulti, dense_name, qvec, sparse_name | None, qsparse, k, *, candidates=20, rrf_k=60) -> list[Hit]`. With `sparse_name` None, ColBERT reranks the dense top `candidates`.
  - `.view(dense_name)`, which returns an object with `search(vector, k, project=None)`, `vector(i)`, `chunk(i)` and `__len__`, so `HybridRetriever` runs on it.

  Storage details:
  - The collection is named `bakeoff`, in `QdrantClient(":memory:")` unless a client is given.
  - Point ids are `0..n-1` with `asdict(chunk)` payload.
  - Dense vectors are named `d:<name>` (COSINE); sparse ones `s:<name>` (`Modifier.IDF` when the flag is True); ColBERT `c:<name>` (`MultiVectorConfig(comparator=MAX_SIM)`, COSINE).

- [ ] **Step 1: Spike** (scratchpad, not committed). In `:memory:` local mode, check three things:
  - a multivector MAX_SIM collection accepts per-point lists of 96-dim rows;
  - a sparse vector without a modifier works;
  - a query with `prefetch=[Prefetch(prefetch=[sparse, dense], query=RrfQuery, limit=20)]`, `query=<multivector>`, `using="c:x"` returns the 20 fused candidates reordered.

  If any of these fails, ledger a ruling: ColBERT reranks in numpy (MaxSim over the fused candidates' stored multivectors). `.reranked` keeps the same signature.
- [ ] **Step 2: Write the failing tests.** They use the `CH2` and `V` fixtures and `FakeSparse` from `tests/test_qdrant_store.py`.
  - `test_dense_names_are_independent`: two dense sets give rankings equal to numpy dot products for each (tie-aware `_same_ranking`).
  - `test_sparse_idf_flag`: with IDF a rare term outranks a common one; without IDF, raw weights decide.
  - `test_fused_equals_our_rrf`: ids and scores (abs 1e-9) equal `rrf([sparse_hits, dense_hits], k, 60)`.
  - `test_colbert_reranks_fused_candidates`: the order equals numpy MaxSim over the fused top 20, and the ids are a subset of them.
  - `test_view_runs_hybrid_retriever`: `HybridRetriever(BM25Index.build(CH2), store.view("x"), lambda: FakeDense(V[2]), min_dense_score=-1.0)` returns hits after `load()`.
  - `test_row_count_mismatch_names_the_vector`: `ValueError` containing `d:x`.
- [ ] **Step 3: Run** `.venv/Scripts/python -m pytest tests/test_bakeoff_store.py -q`. **Expected:** collection error.
- [ ] **Step 4: Implement.**
- [ ] **Step 5: Run** the Step 3 command and the full suite. **Expected:** green.
- [ ] **Step 6: Commit** `feat: in-memory Qdrant store with named vectors for the bake-off`.

### Task 5: Bake-off runner, dense and sparse stages

**Files:**
- Create: `evals/bakeoff.py`
- Test: `tests/test_bakeoff.py`

**Interfaces:**
- Consumes:
  - Tasks 1–4;
  - from `evals.run_retrieval`: `evaluate`, `validate`/`split_problems` (as `main` uses them), `_read_corpus`;
  - from `rag.qdrant_index`: `load_env_file`;
  - `rag.bm25.index_text` and `BM25Index`.
- Produces:
  - `main(argv=None, *, factory=None) -> int`. `factory(candidate) -> embedder | sparse embedder` replaces the real constructors in tests.
  - `run_dense(...)` and `run_sparse(...)` return `{"rows": {name: row}, "selection": select_result, "cpu_winner": name}`. A row is one of:
    - `{"status": "ok", "meta": describe(), "evaluation": evaluate(...), "latency_ms": {"p50", "p95", "runtime"}, "top_cosine": {"answerable": [min, median, max], "unanswerable": [...]}}`;
    - `{"status": "not run", "reason": str}`.
  - CLI: `python -m evals.bakeoff [--stages dense,sparse,fusion,rerank] [--split dev] [--dense NAMES] [--sparse NAMES] [--env-file PATH] [--cache PATH] [--out evals/results/bakeoff-dev.json]`.
  - Results JSON keys: `split`, `golden_digest`, `chunks_digest`, `stages`, `settings` (fastembed, qdrant-client and Ollama versions, `candidates` 20, `rrf_k` 60, `k` 10).

Corpus texts are `index_text(chunk)` over `data/chunks.jsonl` (the served heading chunks; gold by anchor, as `run_retrieval` scores them).

How each piece is measured:
- **Corpus embedding** uses `threads=None` (all cores). Latency uses a second fastembed instance with `threads=1`.
- **Latency:** for each dev question, time `embed_query` plus the store search, bypassing the cache. Warm up with 5 queries; take 3 passes. `runtime` is `"cpu-1-thread"`, `"ollama-gpu"` or `"hosted"`.
- **Dense selection:** on per-question recall@4 of answerable questions, with cost `(tier, size_gb)`. `cpu_winner` is the selection over tier-0 rows.
- **Sparse rows** use `store.sparse`. bm25s uses `BM25Index.search`. Sparse cost is `(size_gb,)`.

- [ ] **Step 1: Write the failing tests.** They run on a 6-chunk corpus and 4 golden items written to `tmp_path`, with chunks injected by monkeypatching `_read_corpus`.
  - `test_dense_stage_scores_available_and_skips_unavailable`: `factory` returns a fake for `bge-small` and `granite-small-r2`, and raises `EmbedderUnavailable("ollama down")` for an Ollama candidate.
    - The JSON rows show two "ok" and one `{"status": "not run", "reason": "ollama down"}`.
    - `selection.winner` is set.
    - The run uses `--dense bge-small,granite-small-r2,embeddinggemma`.
  - `test_results_hold_no_key`: set `OPENAI_API_KEY=sk-test-SECRET` and run with the `openai-3-small` candidate using a MockTransport fake. `"SECRET"` is not in the output file.
  - `test_question_without_sparse_terms_is_a_miss`: an item "how?" scores recall@4 0 under a sparse fake that returns an empty vector, with no exception (Review Focus 5).
  - `test_unknown_candidate_name_exits_2`: argparse error naming the candidate.
  - `test_golden_mismatch_exits_1`: like `run_retrieval`.
- [ ] **Step 2: Run** `.venv/Scripts/python -m pytest tests/test_bakeoff.py -q`. **Expected:** collection error.
- [ ] **Step 3: Implement.** `main` prints one table per stage: name, status, recall@4, MRR@10, nDCG@10, paired recall@4 vs winner, p50/p95, runtime. It ends with `winner:` and `cpu winner:` lines.
- [ ] **Step 4: Run** the Step 2 command and the full suite. **Expected:** green.
- [ ] **Step 5: Commit** `feat: bake-off runner with dense and sparse stages`.

### Task 6: Fusion and rerank stages, and the test confirmation

**Files:**
- Modify: `evals/bakeoff.py`
- Test: `tests/test_bakeoff.py`

**Interfaces:**
- Consumes: Task 5's stage results, `HybridRetriever`, `BakeoffStore.fused`/`.reranked`, and `fastembed.LateInteractionTextEmbedding` and `fastembed.rerank.cross_encoder.TextCrossEncoder` (through `factory` in tests).
- Produces:
  - `run_fusion(...)` and `run_rerank(...)`, with the same row shape as Task 5.
  - `--confirm DEV_JSON`: reads the dev winners and scores only the chosen pipeline plus the served baseline on `--split test`. It refuses (exit 2) with `--split dev`.

The fusion and rerank stages:
- **Fusion stage**, on the dense winner D and the sparse winner S. If the dense stage did not run, D is the first name in `--dense`; the same applies to S.
  - Selection rows:
    - `dense-only` (D);
    - `fused` (D+S by our RRF, `rag.fusion.rrf([sparse, dense], k, 60)`, sparse first). S's hits come from `BM25Index.search` when S is bm25s, and from `store.sparse(S, ...)` otherwise.
  - Cost: `dense-only` (0,), `fused` (1,).
  - Reference row, not selected: `served` (bge-small + bm25s through `HybridRetriever`, `min_dense_score=-1.0`), when D or S differs from it.
  - Engine check, not a row: when S is a Qdrant-native sparse vector, `store.fused(D, S)` must give the same ranked ids as `fused` on every question. P1e part 1 showed the two engines agree, so a difference is a finding. Record it as `"engine_check": {"questions": n, "differ": m}`.
- **Rerank stage**, on the fusion winner's top 20.
  - Rows: `none`, `colbert` (`store.reranked`), `cross-encoder` (TextCrossEncoder over `index_text` of the 20 candidates, reordered by score).
  - Cost: (0,), (1,), (2,).
  - Latency is reported for the rerank step alone and end to end, on one CPU thread.

- [ ] **Step 1: Write the failing tests.**
  - `test_fusion_rows_and_winner`: fakes produce the rows `dense-only` and `fused`, and `selection.winner` is one of them.
  - `test_fusion_with_bm25s_uses_the_bm25_index`: with S = `bm25s`, the stage runs with no sparse vector in the store, and `fused` ranked ids equal `rrf([BM25Index.search(...), store.dense(...)])` per question.
  - `test_engine_check_with_a_native_sparse`: with S a fake fastembed sparse model, `engine_check.differ == 0`.
  - `test_rerank_reorders_within_candidates`: a fake cross-encoder scores by reverse id. The ranked ids are a permutation of the fusion winner's top 20 restricted to the fixture, in reverse id order.
  - `test_confirm_scores_only_the_chosen_pipeline`: a dev JSON with winners runs on the test fixture and writes rows for the chosen pipeline and `served` only.
  - `test_confirm_refuses_dev`: exit 2.
- [ ] **Step 2: Run** `.venv/Scripts/python -m pytest tests/test_bakeoff.py -q`. **Expected:** the new tests fail.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** the Step 2 command and the full suite. **Expected:** green.
- [ ] **Step 5: Commit** `feat: fusion and rerank stages, test-split confirmation`.

### Task 7: Real bake-off, findings and push

**Files:**
- Create: `evals/results/bakeoff-dev.json`, `evals/results/bakeoff-test.json`
- Modify: `docs/DECISIONS.md`, `README.md` (Results), `docs/TASKS.md`
- Test: real-model checks, run once and recorded in the ledger.

- [ ] **Step 1: Downloads** (approved by the owner on 2026-12-03, about 8 GB):
  - `ollama pull embeddinggemma`
  - `ollama pull qwen3-embedding:0.6b`
  - `ollama pull qwen3-embedding:4b`

  **Expected:** each one succeeds. A failed pull leaves that row "not run"; ledger the reason. Fastembed models download on first use.

  Then embed one text with each Ollama model and run `ollama ps`. The processor column must show GPU. If it does not, label those rows `ollama-cpu` and ledger a ruling on their tier.
- [ ] **Step 2: Verify the registry.**
  - Check each prefix against its model card. For fastembed models, check whether fastembed adds its own query prefix; it must not, because Task 1 calls `embed` for both roles.
  - Check the OpenRouter id against `https://openrouter.ai/api/v1/models`, which needs no key.
  - Ledger every correction as a ruling and fix it in `evals/candidates.py` with its test.
- [ ] **Step 3: Run the dev bake-off:** `PYTHONIOENCODING=utf-8 .venv/Scripts/python -m evals.bakeoff --stages dense,sparse,fusion,rerank --split dev --env-file .env --out evals/results/bakeoff-dev.json`.
  - **Expected:** each stage prints a table with a winner and a CPU winner. Hosted rows read "not run: <KEY> is not set" unless the owner added keys.
  - Consistency check: the bge-small dense row's per-question ranked ids equal `evals/results/qdrant-dev.json` `dense`, tie-aware. **Expected:** 0 questions differ. If any differ, use superpowers:systematic-debugging before going on.
  - Ledger the wall time and cache size.
- [ ] **Step 4: Confirm on test, once:** `... -m evals.bakeoff --split test --confirm evals/results/bakeoff-dev.json --out evals/results/bakeoff-test.json`.
- [ ] **Step 5: Write the docs.**
  - `docs/DECISIONS.md` "P1e bake-off findings (date)":
    - one paragraph per stage with the rows, the paired deltas against the winner, the winner and the CPU winner;
    - the Ollama-versus-fastembed Qwen 0.6B drift;
    - the top-cosine spreads for the gate retune;
    - the test confirmation;
    - "labels reviewed by a model, not a human (D18)";
    - no multiple-comparison correction is applied: nine dense candidates make 72 directed paired tests at 95%, so a single "beaten by" can be chance.

    If the winner differs from what serves, say so and leave the switch to the hosting phase. If the rule picks `dense-only`, state what serving it gives up for the hosting decision: hybrid's multi-hop all-gold lead (test 3 of 6 against 0 of 6), which recall@4 does not count.
  - `README.md` Results: a dense-stage table and one line per later stage, with the test confirmation number.
  - `docs/TASKS.md`: tick the bake-off and rerank rows; add rows for the hosting phase's gate retune and model switch if needed.
  - Commit `docs: P1e bake-off results`.
- [ ] **Step 6: Final review and push.**
  - Run the final review per superpowers:executing-plans and the fix pass.
  - Push to `master`. **Expected:** the CI `retrieval-check` passes. No Render deploy, because nothing under the deploy paths changed. `/health` still shows `"retrieval":"hybrid"`.
