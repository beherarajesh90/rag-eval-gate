# Work log

How this project was approached and built, phase by phase: what was decided, why, what went wrong and how it was fixed. Each phase ends with points worth telling in an interview. Exact numbers and the reasoning behind them are in `docs/DECISIONS.md`; this log is the narrative. New entries are added at the bottom as work proceeds.

## How the work is run

Every phase follows the same loop.

1. **Design first.** A written spec (`docs/superpowers/specs/`) states intent, goals, non-goals and anti-goals. Alternatives are recorded with the reason each lost (`docs/DECISIONS.md`, D1 to D18).
2. **Plan.** An implementation plan (`docs/superpowers/plans/`) splits the work into tasks. Each task names exact files, interfaces and tests, and lists the failure modes its tests must cover ("Review Focus").
3. **Build test-first.** For every task, the test is written, run and seen to fail, then the code is written and the test passes, then the whole suite runs. A test that passes before the code exists is treated as a finding about the test.
4. **Ledger.** A working ledger records each task's commits and test results. It also records every decision the plan did not make, in the form "Ruling: what, why, cost if wrong".
5. **Independent review.** A fresh reviewer model reads the whole diff at the end. Critical and Important findings are each fixed with a failing test first. Minor ones are listed as deferred, never silently dropped.
6. **Measure, then claim.** No number is published without its confidence interval. No claim about the live service is made without checking `/health` and the deploy.

Constraints held throughout:
- $0 hosting: Render free, Vercel Hobby and Groq free tier. The public demo never uses a paid key.
- Keys live only in the environment or the platform's secret store.
- The repository is public, so personal details and local paths stay out of it.

---

## P0: Walking skeleton (2026-12-02)

**Goal.** Prove the whole free deployment path end to end before building anything clever: question in, answer with citations out, on a public URL.

**Approach.**
- Picked the FastAPI docs as the corpus and pinned them to one commit. They are open-licensed markdown and easy to judge. Being heavily memorized by LLMs is a known risk, handled later with a closed-book row (D1).
- Inspected the raw markdown before writing the chunker. That found three code-include syntaxes, explicit `{ #id }` heading anchors, repeated headings in release notes, and empty mkdocstrings API stubs.
- Wrote a heading-aware chunker that resolves code includes. Every chunk keeps the exact page anchor, so a citation links to the right section of the public docs.
- Retrieval was BM25 only. Generation used Groq `openai/gpt-oss-120b` with a prompt that allows only facts from the numbered passages, requires `[n]` citations, and defines one exact refusal sentence.
- The FastAPI backend streams Server-Sent Events. It has a per-client rate limit, a global daily cap and an input length limit, and CORS is locked to the frontend. The Next.js frontend streams the answer and shows a wake-up message while the free backend starts.

**Problems and fixes.**
- **Hugging Face Spaces needed a paid plan for Docker** (HTTP 402). Moved to Render's free Docker service with the same Dockerfile, accepting about a minute of cold start (D13).
- **The model wrote fullwidth citation brackets** (`【1】`). The citation parser accepts both forms.
- **The rate limiter saw Render's proxy, not the user.** It now reads the real client from `X-Forwarded-For`, trusting a configured number of proxy hops. A later review found the header could be spoofed, and that was fixed too.
- **Release notes were half the corpus**, and the API reference pages were empty stubs. Both were excluded from the P0 index, with the reason recorded.

**Interview points.**
- Deploy the thinnest end-to-end slice first, because hosting constraints shape every later design choice.
- Read the raw data before writing the parser.

---

## P1: Loaders, chunking, dense retrieval (2026-12-02 to 12-03)

**Goal.** Build a pipeline that works on any document, and measure what each part adds.

**Approach.**
- **Benchmark first (D15).** Before adding models, measured memory and latency against Render's 512 MB. No cross-encoder reranker fits at usable latency there, so the live demo does not rerank, and reranking is measured offline only.
- **Narrowed the corpus (D16).** The benchmark stays FastAPI only. The effort went into generic loaders instead: one `Document` model with markdown, PDF and HTML loaders, for a later "Ingestion Lab" where visitors upload their own files (D14).
- **Four chunking strategies behind one interface:** heading-aware, fixed size with overlap, recursive, and semantic. Every chunk records its character span, so chunk quality can be measured, not guessed.
- **Dense retrieval.** fastembed's ONNX build of `bge-small-en-v1.5`, with corpus vectors built offline and committed. Exact numpy search replaces FAISS, since at 1,193 chunks an index buys nothing. Fused with BM25 by reciprocal rank fusion (RRF).

**Problems and fixes.**
- **Building corpus vectors on the server was impossible.** It took 714 s and 1.25 GB locally. Vectors are built offline, and the server checks parity at startup: the served model must reproduce a committed vector, or the service falls back to BM25 alone.
- **Nonsense questions got confident dense hits.** A cosine gate was tuned to 0.64, after nonsense reached 0.617 while real questions started at 0.663. The thin margin was recorded honestly.
- **Real documents broke the loaders:** inline HTML tags splitting paragraphs, Wikipedia menus and edit links, and PDF titles. Each was fixed with a failing test first. A hardening pass covered hostile input such as huge tables and pathological markup.
- **Fixed and recursive chunks cross section boundaries** (16 of 24 on one page). So span-based chunks are scored by overlap with the gold section, never by anchor.

**Interview points.**
- Measure the hosting limit before choosing the model.
- A reranker that cannot serve is measured offline, not shipped.
- The parity check catches a silent model change between build time and serving time.

---

## P1d: Golden set and retrieval metrics (2026-12-03)

**Goal.** Build a measuring stick before tuning anything.

**Approach.**
- **Gold labels are sections** (page plus heading anchor), not chunk ids, so different chunkings stay comparable (D5).
- **Golden v0.** 100 questions drafted, with single-hop, multi-hop and unanswerable categories, and a dev/test split by page so no page leaks across splits. A fresh-context reviewer model checked every item against the gold sections and pooled candidates: 50 accepted, 44 corrected, 6 rejected. The owner chose this instead of a human review for v0 (D18), so every number from it is labelled "no human review".
- **Metrics:** recall@k, MRR, nDCG and "all gold found" for multi-hop. Each has a 95% bootstrap interval, and comparisons are paired by question.
- **A CI gate on every pull request.** It needs no LLM and no secrets, so pull requests from forks still get checked. It fails only when a metric drops by more than 0.05 **and** the paired interval of the drop excludes 0, which avoids flaky failures (D7).
- **Chunking ablation.** Every config is rebuilt from the raw docs and scored by span overlap. An embedding cache makes reruns take 4 s instead of 516 s.

**Results.**
- Hybrid beats BM25: recall@4 +0.108 [+0.027, +0.216] on test.
- Dense alone and hybrid cannot be separated on recall. On dev, dense ranks the right section higher.
- No chunking config beats the heading chunker.
- The 0.64 nonsense gate stops none of the 10 real-but-unanswerable questions, so abstention has to come from the generator.

**Interview points.**
- Paired bootstrap instead of comparing two separate intervals.
- A gate that cannot flake.
- Saying plainly what the labels are (model-reviewed) instead of overclaiming.

---

## P1e part 1: Qdrant vector store (2026-12-03)

**Goal.** Put a production vector store behind the retrieval code, chosen on evidence, without changing the live service yet.

**Approach.**
- **Chose Qdrant (D17).** The same client runs in-process (no server, no Docker), so tests and CI need no network or key. It also runs against Qdrant Cloud with only a config change, and it does hybrid search natively.
- **Rejected:**
  - Pinecone: no in-process mode, so CI would need a key and fork pull requests would lose the check.
  - pgvector: hand-written hybrid SQL and a running Postgres.
  - FAISS: a library, not a database.
- **`QdrantIndex` has the same interface as the numpy index**, so `HybridRetriever` and the eval do not care where vectors live. Collections are named by a digest of the chunks, so a stale collection can never be served. Opening a collection checks the point count and parity.
- **Measured parity:** Qdrant's search and the numpy search rank the same chunks for every dev question. Qdrant's own fusion matches our RRF after two fixes (below).

**Problems and fixes.**
- **Off-by-one in fusion.** Qdrant counts ranks from 0 inside RRF, so `Rrf(k=61)` equals our RRF with k=60. Found by a test that compared scores, not just order.
- **Tie order.** Qdrant breaks fusion ties by prefetch order, and the first version put dense first while the served hybrid puts lexical first. The final reviewer caught it. A test now forces a tie.
- **Silent wrong target.** Nothing loaded `.env`, so the documented Qdrant Cloud steps would have quietly run against the local folder and "passed". Scripts now read `.env` only with an explicit `--env-file`, and results record which Qdrant answered.
- **A half-finished upload was reported as built.** The build now re-checks count and parity on an existing collection and exits 1 if they fail.
- **A query-time failure of a remote store would have crashed the request.** The hybrid retriever now falls back to BM25 for that query, as it already did for a failed query embedding.
- **A test leaked an environment variable** into the rest of the suite. Caught by the advisor review and fixed.

**Interview points.**
- Keep CI offline and secret-free by picking a store with an in-process mode.
- Prove parity question by question before switching stores.
- An independent reviewer found four real bugs that 361 passing tests had missed.

---

## P1e part 2: Embedding bake-off (2026-12-03, in progress)

**Goal.** Choose the dense model, sparse model, fusion and reranker by measurement on the golden set, not by leaderboard reputation.

**Approach.**
- **Candidates in every runtime that could plausibly serve:**
  - fastembed on CPU: bge-small, granite-small-r2, nomic-v1.5, Qwen3-0.6B;
  - Ollama on the laptop GPU: embeddinggemma, Qwen3-0.6B, Qwen3-4B;
  - free hosted: OpenRouter Nemotron;
  - paid reference only: OpenAI text-embedding-3-small.
- **Same cache and checks for every model.** Each runtime sits behind one small adapter. Every candidate goes through the same sqlite embedding cache, keyed by runtime, model and role, and the same parity check, which catches a model changed under the same tag.
- **Selection rule, written before seeing results.** A candidate is beaten only when another is better by a paired bootstrap that excludes 0. Among the unbeaten, the cheapest to serve wins (CPU < GPU < free hosted < paid). The report also names the best model that serves on one CPU, because that is what the free host can run.
- **Staged, not a full grid:** dense alone, then sparse alone, then the two winners fused, then rerankers on the fused list. Models are chosen on dev; the test split runs once, on the chosen pipeline only.
- **No paid key needed.** Hosted rows are built but read "not run" without a key. The paid row has a hard token cap.

**Problems and fixes.**
- **The plan would have broken if BM25 won the sparse stage.** BM25 lives outside the store, so the fusion stage could not run. Caught at plan review and redesigned before any code: fusion compares "dense only" with "dense + sparse winner", and Qdrant's own fusion becomes a consistency check.
- **Ollama put Qwen3 0.6B partly on the CPU** (28% CPU, 72% GPU) because its default 32k context needs 6 GB. Chunks are at most about 600 tokens, so a 2,048-token context loses nothing and keeps every model fully on the GPU. Models are also unloaded between candidates.
- **The first full run was killed for low system memory.** The cause was a 0.6B model embedding with fastembed's default batch of 256 texts on all cores. Batches are now 16 and corpus threads capped at 4. The cache was filled one model per process, and the cache meant nothing already embedded was lost.
- **Qwen3 0.6B on CPU is slow:** about 0.45 chunks per second, so 50 minutes for the corpus, and 357 ms per query against 19 ms for bge-small. That cost is itself a result.

**Results so far (dev, dense stage; intervals overlap, so no winner is significant yet).**

| model | runtime | recall@4 | MRR@10 | query p50 |
|---|---|---|---|---|
| bge-small (live) | CPU | 0.830 | 0.750 | 19 ms |
| granite-small-r2 | CPU | 0.872 | 0.716 | 18 ms |
| nomic-v1.5 | CPU | 0.830 | 0.696 | 75 ms |
| Qwen3-0.6B | CPU | 0.766 | 0.667 | 357 ms |
| embeddinggemma | GPU | 0.851 | 0.741 | 23 ms |
| Qwen3-0.6B | GPU | 0.766 | 0.648 | 28 ms |
| Qwen3-4B | GPU | 0.830 | 0.745 | 48 ms |

- **Consistency check:** the bake-off's bge-small row ranks the same chunks as the earlier runner on all 52 dev questions, so the new harness measures the same thing.
- **Same model, two runtimes:** Qwen3 0.6B gives the same recall@4 in fastembed and Ollama, and MRR@10 differs slightly (0.667 against 0.648).

**Interview points.**
- Write the selection rule before the results.
- The bigger model is not automatically better: Qwen3-0.6B is the worst here, and slow on CPU.
- Make every expensive step resumable with a cache keyed on everything that changes the output.

*Next: sparse, fusion and rerank stages; one confirmation run on the test split; findings in `docs/DECISIONS.md`.*
