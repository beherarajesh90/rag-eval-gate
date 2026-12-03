# Task checklist

Check items off as they land. Do not start a phase until the previous one is deployed and documented. Details and exit criteria are in `PLAN.md`.

## P0: Walking skeleton
- [x] Create the standalone `rag-eval-gate` repo and verify `git rev-parse --show-toplevel` (D11)
- [x] Create public GitHub remote for the nested repo; copy planning docs into its `docs/`
- [ ] Verify current free-tier limits (HF Spaces, Vercel, Groq, Gemini); record date in `docs/DEPLOYMENT.md` (Groq, HF, Render, Vercel done 2026-12-02; Gemini pending for P2)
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
- [ ] Cross-encoder rerank; benchmark CPU p50/p95
- [ ] Fast review tool (CLI or sheet) for accept/fix/reject, needed by golden v0 (moved from P2)
- [ ] Golden v0 (about 80 retrieval-labeled questions, section-level gold); owner reviews every item (D12)
- [ ] Retrieval metrics (recall@k, MRR, nDCG, all-gold-found) plus bootstrap CIs
- [ ] `evals/ablate.py` including closed-book and chunk-size variants
- [ ] Retrieval check workflow on every PR
- [ ] Hash-keyed index artifact shared by CI and Docker image

## P1b: Ingestion Lab (D14)
- [ ] Lab API: ingest upload or URL into an in-memory session; chunk per strategy; search per method
- [ ] Limits: upload size, PDF pages, text length, parse time; session time limit and memory cap
- [ ] URL fetch with SSRF checks on every redirect
- [ ] Turnstile on lab ingest endpoints
- [ ] Lab page: load, chunk and retrieve views; provider notice before upload

## P2: Generation, judge, calibration
- [ ] Golden categories: multi-hop, version-pinned, unanswerable, injection
- [ ] Pick the label-drafting model (different family from the judge)
- [ ] Claude drafts about 150 questions; owner reviews every item; owner writes about 30 hard cases; dev/test split
- [ ] Generation metrics: faithfulness, relevance, correctness, citation precision, abstention
- [ ] Claude drafts about 150 judge labels; owner reviews every item; owner blind-labels a random subset of about 50
- [ ] Record `label_origin` per item; report correction rate and blind-subset agreement
- [ ] Judge prompt chosen on dev; kappa on test; bias tests
- [ ] Free-tier call arithmetic; fix smoke set size
- [ ] Publish `docs/judge-calibration.md`

## P3: CI gate
- [ ] LLM response cache (hash of prompt, model, params); commit smoke cache
- [ ] Cost guard: max calls and tokens per run
- [ ] `ci_gate.py`: threshold plus paired-bootstrap rule vs `baseline.json`
- [ ] `ci-smoke.yml` with PR comment diff table; fork PRs retrieval-only
- [ ] `nightly-eval.yml` writing `latest.json` and `history.jsonl`
- [ ] Bad-PR test blocks; neutral-PR test passes 10 reruns

## P3b: Lab audit (D14)
- [ ] Question generation from document sections, gold as character spans
- [ ] Hit rate per chunking strategy and retrieval method, with bootstrap intervals and "unverified" label
- [ ] Daily cap on live audits
- [ ] Two openly licensed preset documents with full offline reports

## P4: Hardening and deploy
- [x] Per-client and daily limits with friendly messages (shipped in P0, without slowapi)
- [ ] Turnstile verification
- [ ] Cached preset answers
- [ ] PII redaction; BYOK header stripping
- [ ] Langfuse spans per stage
- [ ] Injection test set in evals
- [ ] Walk the safety checklist in `docs/DEPLOYMENT.md`

## P5: Frontend polish
- [ ] Streaming chat with citation panel
- [ ] Cold-start wake-up UI
- [ ] `/evals`: ablation table, calibration, CI history, latency and cost
- [ ] Thumbs feedback to `/feedback`

## P6: Feedback loop and write-up
- [ ] `evals/promote_failure.py`
- [ ] README: results first, reproducible commands per number
- [ ] Architecture diagram
- [ ] "What failed and why" and contamination sections
- [ ] Optional blog post
