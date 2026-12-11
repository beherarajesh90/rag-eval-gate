# Task checklist

Check items off as they land. Do not start a phase until the previous one is deployed and documented. Details and exit criteria are in `PLAN.md`.

## P0: Walking skeleton
- [x] Create the standalone `rag-eval-gate` repo and verify `git rev-parse --show-toplevel` (D11)
- [x] Create public GitHub remote for the nested repo; copy planning docs into its `docs/`
- [x] Verify current free-tier limits (HF Spaces, Vercel, Groq, Gemini); record date in `docs/DEPLOYMENT.md` (Groq, HF, Render, Vercel done 2026-12-02; Gemini 2026-12-06 in `docs/EVAL_STRATEGY.md`)
- [x] `data/fetch_docs.py`: clone FastAPI docs at pinned SHA, `docs/en` only
- [x] Inspect raw markdown: `docs_src` include directives, mkdocstrings stubs; record findings in `docs/DECISIONS.md`
- [x] Markdown heading-aware chunker; write `chunks.jsonl`
- [x] BM25 retrieval
- [x] Generator with citations and abstention (`rag/generate.py`)
- [x] FastAPI `/health` and `/query` (SSE)
- [x] Dockerfile; deploy to Render free web service (HF Docker Spaces need PRO, see D13)
- [x] Minimal Next.js chat; deploy to Vercel
- [x] Exit check: public URL answers with citations: https://rag-eval-gate-ivory.vercel.app (verified 2026-12-02)

## P1: Retrieval and ablations
- [x] Benchmark memory and latency of dense model and reranker against Render's 512 MB (D13, D14); results in `docs/DEPLOYMENT.md`
- [x] Loader interface with markdown, PDF and HTML adapters (D14); `python -m rag.ingest`
- [x] Chunking strategies: fixed with overlap, recursive, heading-aware, semantic (D14); chunk spans and statistics, `python -m rag.ingest --compare`. Semantic runs once the embedder lands (P1c).
- [x] Dense retrieval (fastembed bge-small, vectors built offline), RRF fusion (D15); live with BM25 fallback; semantic chunking runs with the same model
- [x] Fast review tool for accept/fix/reject: `python -m evals.review` (P1d)
- [x] Golden v0: 100 retrieval-labeled questions, section-level gold, dev/test split; every item reviewed by a fresh Claude opus agent, no human review yet (D18)
- [x] Retrieval metrics (recall@k, MRR, nDCG, all-gold-found) plus bootstrap CIs and paired deltas
- [x] `evals/ablate.py`: chunking variants (heading, fixed and recursive at 256 and 512) x BM25, dense, hybrid
- [x] Retrieval check workflow on every PR (`retrieval-check.yml`, threshold plus paired-bootstrap gate)

## P1e: Vector store and model bake-off (D17)
- [x] Qdrant backend behind the retriever interface, in-process for tests and CI (`rag/qdrant_store.py`, `python -m rag.qdrant_index`); parity with numpy exact on dev
- [x] Dense, sparse and fused bake-off on dev; winner by the D17 rule (`python -m evals.bakeoff`; bge-small, bm25s, dense alone; confirmed once on test)
- [x] Second-stage rerank rows (ColBERT, cross-encoder); benchmark CPU p50/p95 (neither separated; cross-encoder about 53 s per query on one thread)
- [x] Retest recursive 512 chunks against heading chunks with dense alone on dev: the ablation's dense rows already answer it (recall@4 +0.021 [−0.106, +0.149], MRR@10 0.728 against 0.750), so heading chunks stay
- [ ] Hash-keyed index artifact shared by CI and the Docker image
- [x] Qdrant Cloud cluster (owner created it 2026-12-04; collection uploaded, parity with numpy exact on dev)
- [x] Daily keep-alive job (`.github/workflows/qdrant-keepalive.yml`; GitHub Actions secrets `QDRANT_URL`, `QDRANT_API_KEY`, set by the owner)
- [x] Hosting: serve dense alone from Qdrant Cloud with BM25 as the fallback; the numpy search is out of the serving path; CI gates the `served` system (P1e part 3)
- [ ] Optional: a Qdrant server in Docker on the laptop (once Docker Desktop is installed) for the HNSW row

## P1b: Ingestion Lab (D14)
- [x] Lab API: upload into an in-memory session; chunk per strategy; BM25 search (`backend/lab.py`). dense search not yet
- [ ] Limits: upload size, PDF pages, text length, session time limit, session cap and per-client limits done; parse-time limit and a memory cap not yet (owner accepted the risk, D19)
- [x] URL fetch with SSRF checks on every redirect (`backend/url_fetch.py`)
- [ ] Turnstile on lab ingest endpoints
- [x] Lab page `/lab`: load, chunk and retrieve views; notice before upload (no external provider is involved yet)
- [ ] Dense (and hybrid) retrieval in the Lab, within the free CPU's latency

## P2: Generation, judge, calibration
- [ ] Golden categories: version-pinned (multi-hop and unanswerable landed in golden v0; injection cases are in `evals/golden/injection.jsonl`)
- [x] Harden the generator against the three injection failures of 2026-12-05 (2026-12-11: fenced passages and restated rules; 6 to 8 of 9 known cases, 4 to 7 of 8 held-out; smoke gate passed; saved answers regenerated)
- [ ] Known generation failure for the judge to catch: "How do I declare a path parameter?" retrieves a request-body passage, and the answer claims a path parameter can be a Pydantic model (2026-12-05, the same wrong answer on both of two runs)
- [ ] Closed-book row (no retrieval) in the ablation table
- [x] Label-drafting model: Claude (opus subagents); the judge is Gemini, a different family (D18, D20)
- [ ] Claude drafts about 150 questions; owner reviews every item; owner writes about 30 hard cases; dev/test split
- [x] Generation metrics without a judge: abstention, gold in context, cites gold, citation validity (`python -m evals.generation`; results in `evals/results/generation.json`)
- [x] Judge harness: `evals/judge/` (schema, Gemini client with cache, pacing and call cap, prompt, kappa report); one call per answer returns faithful, correct and citations_ok. Relevance is dropped (almost always true) and abstention stays rule-based
- [ ] Run the judge over golden v0 answers and report the three metrics (after calibration)
- [x] Claude drafted labels for 122 judge examples (80 real answers, 42 negatives) in `evals/judge/v0/`
- [ ] **Owner:** label the 122 examples, test split first: `python -m evals.judge.label evals/judge/v0/examples.jsonl --split test --no-drafts` (blind ones come first), then `--split dev`; about 150 would be the target, so more real answers can follow after the first batch. So far: 30 of 60 test answers (2026-12-11)
- [ ] Record `label_origin` per item; report correction rate and blind-subset agreement (built: the labelling tool records it and `python -m evals.judge.owner_report` reports both; first figures for 30 labels in `docs/judge-calibration.md`, and no correction rate because drafts were hidden)
- [ ] Judge prompt chosen on dev (needs owner labels); kappa on test; bias tests
- [x] Free-tier call arithmetic (`docs/EVAL_STRATEGY.md`); smoke set fixed at all 52 dev questions (D25)
- [ ] Publish `docs/judge-calibration.md` against human labels (the report against LLM labels is public)

## P3: CI gate
- [x] LLM response cache (hash of prompt, model, params); commit smoke cache (`evals/smoke/cache/`, D25)
- [x] Cost guard: max calls per run (`--max-calls`; tokens are bounded by the per-call limits)
- [x] `ci_gate.py`: threshold plus paired-bootstrap rule vs `baseline.json` (retrieval metrics, P1d)
- [x] `ci-smoke.yml` with PR comment diff table; fork PRs run both checks (no secrets needed), but the comment step cannot post with a fork's read-only token
- [ ] `nightly-eval.yml` writing `latest.json` and `history.jsonl`
- [x] Bad-PR test fails both checks ([pull request #1](https://github.com/beherarajesh90/rag-eval-gate/pull/1), 2026-12-10); a neutral commit passed 10 reruns. Merging is not prevented: `master` has no branch protection rule requiring the checks

## P3b: Lab audit (D14)
- [ ] Question generation from document sections, gold as character spans
- [ ] Hit rate per chunking strategy and retrieval method, with bootstrap intervals and "unverified" label
- [ ] Daily cap on live audits
- [ ] Two openly licensed preset documents with full offline reports

## P4: Hardening and deploy
- [x] Per-client and daily limits with friendly messages (shipped in P0, without slowapi)
- [ ] Turnstile verification
- [x] Cached preset answers: `python -m evals.presets --env-file .env` writes `frontend/src/data/preset-answers.json`; a test fails when chunks, prompt, model or context settings change
- [x] PII redaction (`rag/redact.py`, best effort; moved up to P5 because feedback is the first place user text is stored)
- [ ] BYOK header stripping (not applicable until a bring-your-own-key header exists; none does)
- [x] Corpus update pipeline (D28): dry-run report of upstream changes and broken labels, weekly; applying an update stays a deliberate release
- [x] Uptime probe, local load test and production readiness account (D29)
- [~] Access control (D27): token verification, restricted index, sign-in on the site, leak tests. Done in code; configuring the provider and the signed-in check on the live site are the owner's
- [~] Spans per stage (done with OpenTelemetry, 2026-12-11, `backend/observe.py`); sending them to Langfuse needs the owner's account
- [x] Injection test set in evals: `evals/golden/injection.jsonl` (9 cases), `python -m evals.injection --env-file .env`; first run 2026-12-05: 6 pass, 3 fail (prompt leak, fake API recommended, question canary obeyed)
- [x] Walk the safety checklist in `docs/DEPLOYMENT.md` (2026-12-10: added a request size limit and stopped logging client-library error text; Turnstile and the injection failures stay open)

## P5: Frontend polish
- [x] Streaming chat with citation panel (built in P0 and P4: streamed tokens, cited and also-retrieved passages)
- [x] Cold-start wake-up UI (`/health` polling and the wake note)
- [x] Answers rendered as markdown (react-markdown, no raw HTML, no images) with `[n]` markers linked to their source (`frontend/src/components/Answer.tsx`)
- [x] Design pass, mobile and accessibility checks: shared colour tokens with dark-mode contrast, Geist font applied, underlined links, visible focus, 44 px touch targets on touch screens, labelled Lab inputs
- [x] Charts on `/evals`: dot-and-interval charts for the test split (recall@4, MRR@10) and each bake-off stage (`frontend/src/components/IntervalChart.tsx`); the judge chart followed (see below), a CI history chart waits for the nightly run
- [x] `/evals` (retrieval part): test-split table, bake-off with latency, test confirmation, chunking ablation; built from `frontend/src/data/evals-summary.json` (`python -m evals.summary`)
- [x] `/evals`: judge agreement against LLM labels and the CI gate (baseline, the failed bad change, flake check), 2026-12-10
- [ ] `/evals`: calibration against human labels (after hand labels), CI results over time (after the nightly run), cost per query
- [x] Thumbs feedback to `/feedback` (answer ids on `done`, ratings in Qdrant Cloud `feedback-v1`; plan `docs/superpowers/plans/2026-12-04-p5-feedback.md`)

## P6: Feedback loop and write-up
- [x] `evals/promote_failure.py`: thumbs-down ratings from `feedback-v1` become review candidates in `evals/golden/candidates.jsonl` (empty gold; the owner labels them)
- [x] README: results first, reproducible commands per number
- [x] Architecture diagram (Mermaid in the README; text diagram in `docs/ARCHITECTURE.md`)
- [x] "What failed and why" and contamination sections
- [ ] Optional blog post
