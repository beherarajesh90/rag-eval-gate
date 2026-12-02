# Deployment (free tier)

Free-tier limits change often. Verify current limits at the start of P0 and again before launch, and record the date.

## Stack

| Layer | Service | Notes |
|---|---|---|
| Frontend | Vercel Hobby (Next.js) | Non-commercial portfolio use. Env: `NEXT_PUBLIC_API_URL` |
| Backend | Hugging Face Spaces, Docker SDK | Free CPU, port 7860, sleeps when idle, ephemeral disk |
| Index | Baked into the Docker image | FAISS plus BM25 from the hash-keyed artifact; no external DB |
| Embeddings and rerank | Local models on CPU | No API cost or rate limit |
| Generator LLM | Groq free tier | Behind a config switch |
| Judge LLM | Gemini free tier | Different provider from the generator |
| Tracing | Langfuse Cloud free | PII-redacted |
| CI | GitHub Actions, public repo | Free minutes |
| Bot protection | Cloudflare Turnstile | Free |

Alternatives considered: Render free web service (512 MB RAM is too small for the reranker, slow cold start), Google Cloud Run (needs a card), Qdrant Cloud or Neon pgvector (adds infrastructure without helping the demo at this corpus size).

## Safety checklist for the public demo

- [ ] Per-IP rate limit (slowapi).
- [ ] Global daily request cap with a friendly "demo quota reached" message.
- [ ] Turnstile token verified server-side on `/query`.
- [ ] Preset example questions with precomputed, cached answers (zero quota use).
- [ ] Cold-start UI: poll `/health`, show "waking server, about 30s".
- [ ] Optional bring-your-own-key header; never logged, never sent to Langfuse.
- [ ] Maximum query length and output token cap.
- [ ] CORS locked to the Vercel origin.
- [ ] PII redaction on queries before logs and traces.
- [ ] Prompt-injection test set passes (no system prompt leak, citations valid).
- [ ] Model names pinned in config and printed in every eval report.

Known limit: the daily cap counter lives in memory and resets when the Space restarts. Provider-side rate limits remain the backstop.

## CI secrets and fork PRs

- Store provider keys as GitHub Actions secrets.
- PRs from forks get no secrets: they run only the deterministic retrieval check.
- Nightly and smoke runs use a per-run call and token cap.

## Deploy flow

1. CI builds the index artifact, keyed by hash(chunks, embedding model, chunk config).
2. `deploy-space.yml` pushes backend code plus artifact reference to the HF Space repo; the image build fetches or rebuilds the same hash.
3. Vercel deploys `frontend/` on push to `main`.
4. `/evals` reads `results/latest.json` and `history.jsonl` from the repo (revalidated), so it needs no backend or LLM calls.

## Cold-start behavior

HF Spaces sleep after inactivity. The frontend shows a wake-up state while polling `/health`. Preset answers are served from static JSON so first-contact recruiters see results immediately even if the Space is asleep.
