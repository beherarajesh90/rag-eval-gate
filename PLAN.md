# PLAN: rag-eval-gate

Hybrid RAG over the FastAPI + Pydantic + Starlette docs, with a human-calibrated LLM judge and a CI gate that blocks quality regressions. Deployed for free, with a public chat demo and a public `/evals` dashboard.

Status: P0 deployed; P1 next. Ingestion Lab added to the roadmap (D14). Last updated 2026-12-02.

## Why this project

Most RAG portfolios are "chat with PDF". Hiring teams for AI Engineer roles want proof that a candidate can measure a RAG system and keep it from regressing. This project is built around that proof:

- an ablation table showing what each retrieval component adds (including a closed-book baseline),
- an LLM judge validated against human labels, with its error rate stated,
- a CI gate that fails on real regressions and does not flake,
- a public `/evals` page recruiters can read without spending any LLM quota.

## Goals, non-goals, anti-goals

Goals
- Hybrid retrieval (BM25 + dense, RRF fusion, cross-encoder rerank) with measured gains.
- Golden dataset of about 150 verified questions plus about 30 hand-written hard cases.
- Calibrated judge: Cohen's kappa on a held-out split, bias tests, honest error rate.
- CI gate: deterministic retrieval checks on every PR, cached smoke generation eval per PR, full eval nightly.
- Free public deployment with abuse protection.

Non-goals
- Agentic or multi-hop orchestration (optional later extension).
- Multi-tenant auth, custom domain, any paid infrastructure.
- Framework lock-in (no LangChain or LlamaIndex).

Anti-goals (failure even if it technically works)
- A flaky CI gate that people learn to ignore.
- Circular judge calibration (LLM-labeled "ground truth").
- A demo that exhausts the free LLM quota in a day.
- Publishing the unrelated contents of the cheat-sheets repo.

## Confirmed decisions

| Area | Decision |
|---|---|
| Corpus | FastAPI + Pydantic + Starlette docs, pinned commit SHAs, `docs/en` only |
| Code style | Plain Python with thin libraries |
| Frontend | Next.js on Vercel Hobby: chat with citations, plus `/evals` dashboard |
| Backend | FastAPI in Docker on a Render free web service (`render.yaml`); Hugging Face Docker Spaces now need PRO (D13) |
| LLMs | Groq (generator), Gemini free tier (judge), OpenRouter free models as fallback; small paid Anthropic/OpenAI budget for offline eval only, never the public demo |
| Golden set and judge labels | Drafted by Claude (different model family from the judge), reviewed by the owner item by item, plus a blind human subset and hand-written hard cases; provenance recorded (`docs/DECISIONS.md` D12) |
| Repo | Nested repo `rag-eval-gate/` inside this folder with its own `.git` and public GitHub remote; parent `.gitignore` excludes it; default `*.vercel.app` and `*.onrender.com` URLs (`docs/DECISIONS.md` D11) |
| Timeline | No deadline; each phase ships publicly |

See `docs/DECISIONS.md` for the decision log and open questions.

## Phases

Each phase ends in a public, working state. Do not start a phase before the previous one is deployed and documented. Task checklists live in `docs/TASKS.md`.

### P0: Walking skeleton
Ingest FastAPI docs only, BM25-only retrieval, one LLM call, minimal API on Render (free Docker web service), hello chat on Vercel. Proves the whole free deploy path early.
Also in P0: inspect the raw markdown before designing the chunker (include directives for `docs_src/`, mkdocstrings stubs, translations).
Exit: a public URL answers a question with citations.

### P1: Retrieval and ablations
Start with a memory and latency benchmark of the dense model and reranker on Render's 512 MB instance. Add a loader interface (markdown, PDF, HTML adapters) and pluggable chunking strategies (fixed with overlap, recursive, heading-aware, semantic). Ingest all three projects. Add dense retrieval, RRF fusion, reranker, metadata filter. Build golden v0 (retrieval labels, about 80 questions). Produce the ablation table with confidence intervals, including closed-book (no retrieval) and the chunking strategies.
Exit: `evals/ablate.py` reproduces the table; the retrieval check runs on every PR.

### P1b: Ingestion Lab (D14)
Public page that loads an uploaded document or a URL and shows each stage: extracted text and structure, chunk boundaries per strategy, retrieved chunks per method. No LLM calls. In-memory sessions with a time limit, upload and fetch limits, SSRF checks, Turnstile on ingest endpoints.
Exit: a visitor can upload a PDF or paste a URL and inspect load, chunk and retrieve on the live site.

### P2: Generation, judge, calibration
Full golden set with categories. Generation metrics (faithfulness, answer relevance, correctness, citation precision, abstention). Human labels, judge prompt chosen on a dev split, kappa reported on a held-out split, bias tests. Free-tier call arithmetic done here, before the smoke set size is fixed.
Exit: calibration report published in `docs/`.

### P3: CI gate
Smoke and nightly workflows, paired-bootstrap gate, `baseline.json`, PR comment with metric diff, cost guard, LLM response cache.
Exit: a deliberately bad PR is blocked; a neutral PR passes 10 reruns with zero false failures.

### P3b: Lab audit (D14)
Auto-generated questions from a visitor's document compare chunking strategies and retrieval methods by hit rate, with bootstrap intervals and an "unverified" label. Two preset documents get full offline reports, including faithfulness and abstention from the calibrated judge.
Exit: live audit works within its daily cap; preset reports load without quota.

### P4: Hardening and deploy
Rate limit, daily cap, Turnstile, cached preset answers, cold-start UI, PII redaction, injection tests, Langfuse tracing.
Exit: abuse checklist in `docs/DEPLOYMENT.md` passes.

### P5: Frontend polish
Streaming chat with citation panel, `/evals` dashboard fed from CI results.
Exit: a recruiter can understand the project from the site alone in under two minutes.

### P6: Feedback loop and write-up
`promote_failure.py`, results-first README, architecture diagram, "what failed and why" section, contamination note, optional blog post.
Exit: README leads with the results table; every number links to a reproducible command.

## Risks

- Free-tier models and limits drift. Mitigation: config-driven, pinned names, recorded in every report, re-verify at the start of each phase.
- Reranker latency on free CPU. Mitigation: benchmark in P1, reduce candidates or use a smaller cross-encoder.
- Render free service sleeps after 15 minutes idle (about 1 minute to wake) and has ephemeral disk. Mitigation: cold-start UI; in-memory counters are acceptable.
- Judge noise or bias. Mitigation: held-out calibration, state the error rate.
- Circular calibration, because an LLM drafts the labels. Mitigation: different model family from the judge, owner reviews every item, blind human subset, provenance tracked, honest disclosure.
- CI rate limits. Mitigation: cache, small smoke subset, nightly full run.
- LLM memorization of these docs inflates answer quality. Mitigation: closed-book row, version-pinned questions, contamination note.
- Public uploads and URL fetching (P1b) open abuse and SSRF risks. Mitigation: size and time limits, private-address checks on every redirect, in-memory sessions only, Turnstile on ingest endpoints.
- Scope creep. Mitigation: phase gates above.

## End-to-end verification

1. Build the index, run unit tests (chunking, fusion, metrics, bootstrap, gate logic).
2. Regenerate the ablation table; numbers match the `/evals` page.
3. Run judge calibration; kappa on the held-out split matches the report.
4. Open a PR that degrades retrieval: CI fails with a diff comment. Open a neutral PR: passes. Rerun 10 times: no flakes.
5. Build the backend image locally; exercise `/health`, `/query` with and without a Turnstile token, the rate limit, and the daily cap.
6. Deploy; load the public URL cold, confirm the wake-up UI, ask a preset and a free-form question, open `/evals`.
7. Run the injection set: no system prompt leak, citations still point to real chunks.
8. Confirm Langfuse shows per-stage latency and that no BYOK key or raw PII appears in traces.

## First steps after approval

1. Create `rag-eval-gate/` in this folder, run `git init` inside it, and add it to the private parent repo's `.gitignore` (`docs/DECISIONS.md` D11). Verify with `git rev-parse --show-toplevel` from inside it.
2. Copy this planning folder's docs into the nested repo's `docs/`.
3. Start P0 using the checklist in `docs/TASKS.md`.
