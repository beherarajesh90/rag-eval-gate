# Vector store and embedding models: design

Date: 2026-12-03. Status: design approved in conversation; this document records it (D17).

## Intent

Today dense retrieval is a numpy dot product over vectors committed to the repo (P1c). It works at 1,193 chunks, but it is not what an AI engineer uses in production, and it cannot take uploads. The owner wants the project to use the tools the industry uses, chosen by evidence rather than by what fits a free machine. Deployment is set aside while this is decided: the choice of store and models comes first, hosting follows it.

The project's own angle is evaluation, so the models are picked by a bake-off on the golden set, not by leaderboard reputation.

## Goals

- A real vector store behind the retrieval code, with hybrid (dense + sparse) search, metadata filtering, and upserts and deletes for uploads.
- A measured choice of dense model, sparse model and second-stage reranker, with confidence intervals, recorded in the eval reports.
- Tests and the per-PR retrieval eval keep running offline with no secrets, so pull requests from forks still get the retrieval check (spec item 8).

## Non-goals

- Hosting decisions (where Qdrant and the query embedder run in production). Revisited after the bake-off. Until then the live service is unchanged: numpy plus bge-small, as deployed in P1c, with its `/health`, parity check and BM25 fallback. D4 (index inside the image) stands until the hosting decision.
- Image embedding. The OpenRouter `nvidia/llama-nemotron-embed-vl-1b-v2:free` model is noted for the later image-loader plan.
- Fine-tuning an embedding model.

## Anti-goals

- Picking a model because a leaderboard ranks it first. MTEB scores come from other corpora and other tracks; only our golden set decides.
- User uploads sent to a free hosted endpoint whose provider may log or train on them.
- A CI retrieval check that needs network access or an API key.

## Approaches considered

- **Qdrant (chosen).** Open source (Apache 2.0). The same `qdrant-client` runs in-process (`QdrantClient(":memory:")` or a local path) and against Qdrant Cloud. Verified on 2026-12-03 with qdrant-client 1.20.0: in-process mode runs a query with a dense prefetch, a sparse prefetch, RRF fusion and a payload filter, with no server and no Docker. Named vectors let one collection hold several embedding models. Qdrant maintains fastembed, which the project already uses. Free cloud cluster: 1 GB RAM, 0.5 vCPU, 4 GB disk; suspended after 1 week unused and deleted after 4 weeks.
- **Pinecone.** The best-known managed store, with hosted embedding (`llama-text-embed-v2`, `multilingual-e5-large`, OpenAI models, sparse `pinecone-sparse-english-v0`) and a free Starter plan (2 GB, 1M reads and 2M writes a month, us-east-1 only). Rejected as the primary store: no in-process mode (the local emulator needs Docker), so CI needs a key and fork PRs lose the retrieval check. It can be added later as a second backend to show portability.
- **pgvector on Neon.** One Postgres for vectors, full-text search and metadata, common in companies. Rejected: hybrid fusion is hand-written SQL, and tests need a running Postgres.
- **FAISS.** A library, not a database: no filtering, upserts or persistence. Not used; the existing exact numpy search plays its role as the reference.

## Design

### Store

- One Qdrant collection per corpus build. Points carry the chunk id, source, anchor, URL, project (benchmark corpus or an upload id) and chunk text as payload; the filter on `project` separates the benchmark from uploads.
- One named dense vector per candidate model and one named sparse vector per sparse candidate, so the bake-off searches the same points with different models.
- Hybrid search runs inside Qdrant: a dense prefetch and a sparse prefetch fused with RRF. The current Python RRF (`rag/fusion.py`) stays as an ablation row: "Qdrant fusion" against "our fusion" should match; a difference is a finding.
- The exact numpy search stays as a reference row. In-process Qdrant searches exactly, and at 1,193 points a Qdrant server would not build an HNSW index under its default threshold, so the "what HNSW loses" row waits for the hosting phase, when a server exists and indexing can be forced. It is not part of P1e.
- Tests and CI use in-process Qdrant. Retrieval code depends on an interface (the current `DenseIndex.search(vector, k, project)` shape, widened as the plan needs), so `HybridRetriever` and the eval do not depend on where Qdrant runs.

### Embedding candidates

All candidates embed the same chunks (heading path plus text, as BM25 indexes them) and answer the same golden questions. The laptop (Ryzen 7 6800HS, 16 threads, 39 GB RAM, RTX 3060 Laptop GPU, Ollama installed) runs the bake-off.

Dense:

| Model | Runtime | Dim | Why it is in the bake-off |
|---|---|---|---|
| `BAAI/bge-small-en-v1.5` | fastembed (CPU) | 384 | Current baseline; serves on one CPU. |
| `ibm-granite/granite-embedding-small-english-r2` | fastembed (CPU) | 384 | Recent small English model with a long context; same serving cost as the baseline. |
| `nomic-ai/nomic-embed-text-v1.5` | fastembed (CPU) | 768 | Mid-size, 8k context, Matryoshka dimensions (can be shortened). |
| `Qwen/Qwen3-Embedding-0.6B` | fastembed (CPU) and Ollama (GPU) | 1024 | Modern LLM-based embedder small enough to serve on a CPU; running it in both runtimes measures runtime drift. |
| `embeddinggemma` (300M) | Ollama (GPU) | 768 | Google's small model, reported first among models under 500M parameters at launch. |
| `qwen3-embedding:4b` | Ollama (GPU) | up to 2560 | Ceiling: the strongest model that fits the laptop GPU (quantized). Laptop-only. |
| `nvidia/nemotron-3.5-embed-1b:free` | OpenRouter (hosted, free) | 2048, can be shortened | Free hosted option; no local compute. |
| `text-embedding-3-small` | OpenAI API (paid) | 1536 | Offline reference row only, never served. Costs well under a cent per corpus build. |

Left out: `bge-large`, `mxbai-embed-large` and `bge-m3` (older or heavier than the models above at similar expected quality; Ollama serves only bge-m3's dense output), `qwen3-embedding:8b` (does not fit the 6 GB GPU without spilling to CPU; add it only if the 4B model wins clearly).

Sparse:

| Model | Why |
|---|---|
| `bm25s` (current) | Baseline. |
| `Qdrant/bm25` | The same algorithm stored natively in Qdrant; must match bm25s closely, or the difference is a finding. |
| `prithivida/Splade_PP_en_v1` | Learned sparse (SPLADE++): expands terms, aimed at the vocabulary mismatch dense retrieval fixes today. |
| `Qdrant/minicoil-v1` | Qdrant's newer light sparse model; cheap to serve. |

Second stage (reranking the fused top candidates):

| Model | Why |
|---|---|
| `answerdotai/answerai-colbert-small-v1` | Late interaction (ColBERT) through Qdrant multivectors; 0.13 GB, the reranker most likely to serve live (D15 dropped the cross-encoder for cost). |
| `BAAI/bge-reranker-v2-m3` (int8) | Cross-encoder ceiling, offline. |

Exact model tags (Ollama, OpenRouter) and dimensions are confirmed when the plan is written; every model id, runtime and version is pinned in the vector metadata and in every eval report.

### Selection rule

- Selection is staged, not a full grid: dense models alone (dense recall), then sparse models alone, then the best dense with the best sparse fused (Qdrant fusion and our RRF), then each second-stage reranker on that fused list. Each stage keeps its winner.
- Models are chosen on the dev split; the test split is run once, to confirm the final pipeline, and its number is the one published. Both splits live in one versioned file (`evals/golden/v0/items.jsonl`, a `split` field per item).
- "Better" means a paired bootstrap on the same questions shows a difference whose interval excludes 0 (the D7 method), not non-overlapping per-model intervals.
- If no candidate beats the cheaper one, the cheaper one wins, and the report says the golden set could not separate them. With a small v0 that is a likely and acceptable outcome: the table still shows the measured gaps.
- The report names two results: the quality winner and the best model that can serve on one CPU. If they differ, the hosting decision chooses between them (a laptop-only or hosted winner needs a GPU host or a hosted endpoint). A hosted model never embeds uploads; if one serves the benchmark, uploads use the best local model in their own named vector.

- Primary metric: retrieval recall@k on the golden set (k as set in P1d), with bootstrap confidence intervals; MRR and nDCG reported alongside.
- The winner is the best model whose interval does not overlap a better one's. When intervals overlap, the cheaper one to serve wins, in this order: local CPU, local GPU, free hosted, paid.
- Query latency per model (laptop CPU, one thread, to stand in for a small server) is reported beside quality.

### Constraints

- The public demo never uses a paid key (unchanged). Paid models are reference rows only.
- Uploads are embedded only by local models; free hosted endpoints may log requests or train on them.
- A query must be embedded by the same model and runtime that embedded the corpus. The parity check from P1c (the serving model reproduces a committed vector) carries over to every runtime.
- Free endpoints are rate-limited; the bake-off caches embeddings by hash of (model, runtime, text) so reruns cost nothing. The cache stays on the laptop, not in git.
- CI (per PR, offline, no secrets) scores the served configuration and the baseline, using models that run on the CI CPU. The full bake-off table is a laptop run; its results JSON is committed, not its vectors. Committed vectors are only those of the served model, as today.
- The nonsense gate (`MIN_DENSE_SCORE`, tuned to 0.64 for bge-small) is retuned for whichever dense model serves, on the unanswerable questions. Fused Qdrant scores are RRF scores, not cosines, so the gate reads the dense prefetch's top cosine, not the fused score.
- fastembed 0.9.1 lists `granite-embedding-small-english-r2` and `Qwen3-Embedding-0.6B` (checked 2026-12-03). A model that fails to load in its stated runtime is dropped from the bake-off, not moved to another runtime, so serving costs stay comparable.

## Order

1. **P1d: golden set v0 and retrieval metrics** (recall@k, MRR, nDCG, paired bootstrap), built against the retriever interface, not the store. The measuring stick comes first.
2. **P1e: Qdrant backend and the bake-off.** Qdrant behind the interface, in-process for tests and CI; the candidates above embedded into named vectors; the ablation table; the winner chosen by the rule above and recorded as a decision. The Qdrant integration can start while golden labels are still under the owner's review (D12); the bake-off results wait for reviewed labels. P1e does not change the live service.
3. Hosting, locked in by the owner on 2026-12-03 (option 1, $0): the backend stays on Render free and embeds questions with the winning CPU model; the vectors move to a Qdrant Cloud free cluster (1 GB RAM, 4 GB disk); a daily GitHub Actions ping keeps the cluster from being suspended after a week idle. Qdrant Cloud's free hosted models (BM25, `all-MiniLM-L6-v2`) are used only if they win the bake-off. A model that cannot serve on Render's CPU (laptop GPU or hosted) wins only if its margin justifies a paid host, which would be a new decision. Creating the Qdrant Cloud account and cluster is an owner action.

## Left to the builder

Collection naming and versioning, HNSW and quantization settings (defaults first), batch sizes, the cache format, how the laptop runs Ollama during the bake-off, and the exact widened retriever interface.
