# Design: rag-eval-gate

Date: 2026-12-02. Status: approved by the owner; P0 deployed. Amended by D13 (backend on Render) and D14 (Ingestion Lab, `2026-12-02-ingestion-lab-design.md`).

## Intent and why

The owner wants a portfolio project that stands out for AI Engineer roles. Tutorial RAG apps are common; what is rare is a RAG system with measured quality: an ablation table, a judge validated against human labels, and a CI gate that blocks regressions. The deliverable is a free, public demo plus a public `/evals` dashboard that lets a recruiter see the evidence without running a query.

## Goals

- Hybrid retrieval (BM25 plus dense, RRF, cross-encoder rerank) over the FastAPI docs (narrowed from three doc sets by D16), with measured component gains. The live demo does not rerank (D15).
- A golden dataset with single-hop, multi-hop, version-pinned, unanswerable, and injection categories, human-verified, with a held-out test split.
- A calibrated LLM judge: kappa on held-out data, bias tests, stated error rate.
- A non-flaky CI gate: deterministic retrieval check on every PR, cached smoke generation eval per PR, full eval nightly.
- Free deployment with abuse protection.

## Non-goals

Agentic orchestration, multi-tenant auth, custom domain, paid infrastructure, framework-based pipeline.

## Anti-goals

Flaky gate, circular calibration, quota-draining demo, publishing unrelated repo contents.

## Constraints

- Everything on free tiers; limits change and must be re-verified.
- Render free web service (D13): 512 MB RAM, small CPU share, sleeps after 15 minutes idle, ephemeral disk.
- No LLM secrets available to fork PRs.
- Labels are drafted by Claude and reviewed by the project owner; the owner is the final authority and must review every item and blind-label a subset (see `docs/EVAL_STRATEGY.md`, "Label provenance").
- Code lives in its own standalone public repo; nothing outside it is published (D11).

## Approaches considered

### Orchestration
- A. Plain Python with thin libraries. Chosen. Shows internals, small image, easy to explain in interviews. More code to write.
- B. LlamaIndex. Faster start, recognizable name, more abstraction to defend.
- C. LangChain/LangGraph. Most recognized, heaviest dependency footprint, hides the parts being evaluated.

### Backend hosting
- A. Hugging Face Spaces (Docker). Chosen first. Enough RAM for local embedder and reranker. Superseded: Docker Spaces now need a paid PRO plan (D13).
- B. Render free. Chosen in P0 (D13). 512 MB RAM may be too little for local embedder and reranker; measured at the start of P1, with small, quantized or hosted models as the fallback. About 1 minute to wake.
- C. Cloud Run. Generous limits but needs a billing card.

### Retrieval store
- A. Index baked into the image (FAISS plus BM25). Chosen. No external dependency, fits the corpus size.
- B. Qdrant Cloud free. Native hybrid, but adds a network dependency and a second free tier to track.
- C. Neon Postgres with pgvector and full-text search. One database for hybrid search, but adds latency and infrastructure with no benefit at this size.

### Gate design
- A. Threshold plus paired-bootstrap significance, retrieval on every PR, generation on a smoke subset, full run nightly. Chosen. Deterministic where possible; honest about smoke-set power.
- B. Fixed thresholds only. Simpler, flaky under LLM noise.
- C. Full eval on every PR. Most coverage, exceeds free-tier limits.

## Decisions the owner made

Corpus (FastAPI docs; Pydantic and Starlette dropped by D16), Next.js chat plus `/evals` dashboard, plain Python pipeline, synthetic-draft plus human-verified golden set, public monorepo with default subdomains, multiple free LLM providers plus a small paid budget for offline runs, no fixed deadline.

## Left to the builder

Chunk size and overlap (decided by ablation), reranker model (decided by latency benchmark), exact model names (verify at build time), smoke set size (free-tier arithmetic), thresholds for the gate (set from baseline variance), handling of code includes and API stubs (decided after inspecting raw files).

## Open for the owner

Nothing blocking. Before P2, set aside review time (about 150 questions, about 150 judge examples, about 50 blind labels). See `docs/DECISIONS.md`, D11, D12, and open questions.

## Detail docs

`PLAN.md` (phases and verification), `docs/ARCHITECTURE.md`, `docs/EVAL_STRATEGY.md`, `docs/DEPLOYMENT.md`, `docs/TASKS.md`, `docs/DECISIONS.md`.
