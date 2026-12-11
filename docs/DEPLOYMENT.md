# Deployment (free tier)

Free-tier limits change often. Verify current limits at the start of P0 and again before launch, and record the date.

## Stack

| Layer | Service | Notes |
|---|---|---|
| Frontend | Vercel Hobby (Next.js) | Non-commercial portfolio use. Env: `NEXT_PUBLIC_API_URL` |
| Backend | Render free web service, Docker (`render.yaml`) | Sleeps after 15 min idle, about 1 min to wake, 750 free instance hours/month, ephemeral disk, `PORT` set by Render |
| Index | Baked into the Docker image | FAISS plus BM25 from the hash-keyed artifact; no external DB |
| Embeddings and rerank | Local models on CPU | No API cost or rate limit |
| Generator LLM | Groq free tier | Behind a config switch |
| Judge LLM | Gemini free tier | Different provider from the generator |
| Tracing | Langfuse Cloud free | PII-redacted |
| CI | GitHub Actions, public repo | Free minutes |
| Bot protection | Cloudflare Turnstile | Free |

Alternatives considered at planning time: Render free web service (512 MB RAM is too small for the P1 reranker, slow cold start; now the P0 host, see D13), Google Cloud Run (needs a card), Qdrant Cloud or Neon pgvector (adds infrastructure without helping the demo at this corpus size).

## Safety checklist for the public demo

- [x] Per-client limits (in-process sliding windows, keyed on the real client IP behind Render's proxies): 5 per minute (429 `rate_limited`, Retry-After 60) and 10 per day.
- [x] Global daily request cap (100 on Render) with a friendly "demo quota reached" message.
- [ ] Turnstile token verified server-side on `/query`. Not built: it needs a Cloudflare account, which is the owner's to create.
- [x] Preset example questions with precomputed, cached answers (zero quota use): `frontend/src/data/preset-answers.json`.
- [x] Cold-start UI: poll `/health`; show a "waking server, about a minute" note when a question has had no reply for 3 seconds.
- Not applicable: bring-your-own-key header. None exists, so there is nothing to keep out of logs.
- [x] Maximum query length (500 characters) and output token cap (`max_completion_tokens=1024`, reasoning included).
- [x] Request size limit: `/query` and `/feedback` refuse a body over 16 KB (413) before reading or parsing it (`backend/body_limit.py`, 2026-12-10). The length check alone ran after the whole body had been read. `/lab` uploads keep their own 5 MB limit.
- [x] CORS locked to the Vercel origin (`ALLOWED_ORIGIN`).
- [x] No question text in logs or traces: a query logs only its length and project, and no traces exist. Stored feedback is redacted (`rag/redact.py`, best effort). Where the dense load, a dense query or the answer stream fails, the log gives the error's type and status without a library's message, which could carry the question or a key (2026-12-10). An unexpected error elsewhere, for example in a Lab upload, is still logged by the server with its message.
- [ ] Prompt-injection test set passes (no system prompt leak, citations valid). Hardened 2026-12-11: no leak and no invalid citation on 17 cases, but one case in each set still makes the answer include a string the asker chose (8 of 9 known, 7 of 8 held-out). A plausible false passage in the corpus would still be believed.
- [ ] Model names pinned in config and printed in every eval report. Pinned, and the generation, injection, smoke and saved-answer files record the generator. `baseline.json` and `qdrant-dev.json` record the embedding model too (2026-12-11). The generation, injection, smoke and saved-answer files do not record the embedding model.

Known limit: the daily cap counter lives in memory and resets when the service restarts or sleeps. Provider-side rate limits remain the backstop.

## CI secrets and fork PRs

- Store provider keys as GitHub Actions secrets.
- PRs from forks get no secrets: they run only the deterministic retrieval check.
- Nightly and smoke runs use a per-run call and token cap.

## Deploy flow

1. CI builds the index artifact, keyed by hash(chunks, embedding model, chunk config).
2. Render rebuilds the backend image from `render.yaml` when backend files change on `master` (P0 builds the index inside the image; P1 moves to the hash-keyed artifact).
3. Vercel deploys `frontend/` (P0: `vercel deploy --prod` from the CLI; connect the Git repo for deploys on push).
4. `/evals` reads `results/latest.json` and `history.jsonl` from the repo (revalidated), so it needs no backend or LLM calls.

## Cold-start behavior

The Render free service sleeps after 15 minutes without traffic. The frontend shows a wake-up state while polling `/health`. The three example questions have saved answers in `frontend/src/data/preset-answers.json`, shown without a server call, so first-time visitors see a cited answer immediately even while the backend is asleep. Regenerate them with `python -m evals.presets --env-file .env` (needs `GROQ_API_KEY` and `QDRANT_URL`; it waits for dense retrieval and refuses to write errors, abstentions or uncited answers). `tests/test_presets.py` fails when the chunks, prompt, model, `TOP_K` or context budget change, so a pull request that changes them must regenerate; a fork pull request cannot, since it has no keys, and the owner regenerates after merging.

## Verified provider facts (2026-12-02)

Sources: Groq docs (`console.groq.com/docs/rate-limits`, `/docs/models`, `/docs/deprecations`), Hugging Face Hub docs, Vercel docs. Re-verify before launch; free tiers change.

**Generator model: `openai/gpt-oss-120b` on Groq.** Fallbacks listed in the same docs: `openai/gpt-oss-20b`, `qwen/qwen3.8-27b`. The `llama-3.1-8b-instant` and `llama-3.3-70b-versatile` models show a shutdown date of 2026-08-16 on the deprecations page even though the models page still lists them; do not use them.

**Groq limits for the gpt-oss and qwen3.8 models (rate-limits page, may be the base Developer-plan table; confirm the Free plan in the console):** 30 requests/minute, 1,000 requests/day, 8,000 tokens/minute, 200,000 tokens/day. One third-party article claims a free-tier cut on 2026-12-14 to 10 requests/minute and 100 requests/day; unconfirmed, no official source found.

**Consequence for the design:** a RAG request is roughly 3,000 to 5,000 tokens (prompt plus answer), so the 8,000 tokens/minute limit allows about one request a minute and the 200,000 tokens/day limit allows about 40 to 60 requests a day across all visitors. Therefore (planning estimate; the live measurement below is about 750 tokens per request): code defaults are `TOP_K=4`, `DAILY_CAP=30`, `PER_IP_PER_MINUTE=2`, `PER_IP_PER_DAY=10`, output capped at 1024 tokens including reasoning, and Render sets `DAILY_CAP=100`, `PER_IP_PER_MINUTE=5`; preset questions must be served from cached answers (done in P4: `frontend/src/data/preset-answers.json`, regenerated with `python -m evals.presets --env-file .env`); add a second free provider (Gemini or OpenRouter) as a fallback before launch; the provider 429 must surface as a friendly error, never a hang.

**Hugging Face Spaces (not used, see D13):** on 2026-12-02 `create_repo(space_sdk="docker")` returned 402: "hosting Gradio and Docker Spaces on free cpu-basic requires a PRO subscription". Earlier facts, kept for reference: free CPU Basic is 2 vCPU, 16 GB RAM, 50 GB disk; sleeps after 48 hours of inactivity and wakes on the next visit; custom sleep time needs paid hardware. Git pushes reject non-LFS files over 10 MB (keep `data/chunks.jsonl` under that or use LFS). Space secrets are runtime variables; the Docker build must not depend on them (our index build needs no key).

**Vercel Hobby:** non-commercial personal use only (a portfolio demo qualifies); function duration cap 300 s on current docs.

### Measured token budget per request (updated after Task 5)

- Chunks: median 154, p95 467, max 500 approx tokens (`data/chunks.jsonl`).
- Context is capped at 2,400 tokens by `fit_context`; with `TOP_K=4` the worst case is 2,000.
- System prompt about 200 tokens; question at most 125 (500 characters).
- Completion: `max_completion_tokens=1024`, reasoning at `reasoning_effort="low"` and excluded from the response. Groq's docs do not say whether reasoning tokens count toward the cap; assume they do.
- Worst case about 3,750 tokens per request; typical about 1,500 (four median chunks, short reasoning, short answer).
- Against 8,000 tokens/minute and 200,000 tokens/day: about 2 to 5 requests a minute and 50 to 130 a day. Measured usage is lower (see 2026-12-10 below). The cap is 100 a day on Render (`render.yaml`); 30 is the default for local runs.

Note on CORS: `ALLOWED_ORIGIN` takes a comma-separated list (trailing slashes ignored), for example `https://<project>.vercel.app,http://localhost:3000`. Vercel preview-deployment URLs are not allowed and will show CORS errors; test against production or add the preview URL explicitly.

### Live Groq check (2026-12-02, `openai/gpt-oss-120b`, reasoning_effort=low, include_reasoning=false)

- Streamed deltas carried only `role` and `content`; no reasoning text reached the answer.
- `finish_reason=stop` on every call; reasoning used 8 to 38 tokens; full requests used 670 to 780 tokens (prompt about 550 to 690, completion 30 to 230).
- First token in 0.3 to 0.8 s; whole answer in about 1 s.
- Off-topic question ("What is the capital of France?") returned exactly the abstention sentence at temperature 0 and 0.6. Temperature stays 0: no repetition or truncation seen.
- Superseded by the measurement of 2026-12-10 below. At about 750 tokens per request, 200,000 tokens/day allows roughly 250 requests a day; the 8,000 tokens/minute limit allows roughly 10 a minute. Render runs with a cap of 100 a day (`render.yaml`).
- gpt-oss often cites as `【2】` instead of `[2]`; the parser accepts both, and the prompt asks for ASCII brackets.

### Groq token use with the dense retriever (2026-12-10)

52 dev questions, `openai/gpt-oss-120b`, usage read from the API's response: 68,460 tokens in total, mean 1,316 a request, largest 1,977. This is about 150 requests in the 200,000 tokens/day pool, and about 6 a minute against 8,000 tokens/minute. A full refresh of the smoke cache therefore costs about a third of the day, shared with the public demo, and must be paced at 10 seconds or more. The hardened prompt of 2026-12-11 is about 200 tokens longer (estimated from the message text, not from API usage), so take about 1,500 a request: about 130 requests a day, 5 a minute, a full smoke refresh about two fifths of the day, and the live cap of 100 queries about three quarters of the pool.

### Render (backend host, verified 2026-12-02)

- Free web services spin down after 15 minutes without inbound traffic and take about a minute to start on the next request. Spun-down services use no free instance hours (750 per workspace per month).
- Filesystem is ephemeral; no persistent disk. The index is built into the image, so nothing is lost on spin-down.
- Render may restart a free service at any time. The in-memory daily cap resets then; Groq's own limits remain the backstop.
- The service is created from `render.yaml` (New > Blueprint). `GROQ_API_KEY` is `sync: false`: entered in the dashboard, never committed. The container listens on Render's `PORT`.
- Source: render.com/docs/free.
- Proxy chain, measured 2026-12-02 from one network with a spoofed header: `X-Forwarded-For` arrives as `[client-supplied..., real client, Render edge (public), Render internal (private)]`. The rightmost entry is a shared private address, so keying the per-IP limit on it would make one bucket for every visitor. `TRUSTED_PROXY_HOPS=2` (set in `render.yaml`) keys on the real client entry; a spoofed left value cannot move it.

### P1 model benchmark (2026-12-02)

Render free is 0.1 CPU and 512 MB RAM (render.com/docs/compute-plans). Measured locally on Windows, one process per model, one thread (`OMP_NUM_THREADS=1`, `torch.set_num_threads(1)`, fastembed `threads=1`), on the real FastAPI chunks (most are long and truncated at 512 tokens). Memory is the Windows working set, so treat it as approximate. Render's 0.1 CPU should be roughly 10 times slower than one local thread. That factor is an estimate, not a measurement.

| Setup | RSS after load | Peak | Work measured | Time (one local thread) |
|---|---|---|---|---|
| Python + bm25s + chunks (baseline) | 56 MB | 56 MB | n/a | n/a |
| fastembed (ONNX) bge-small-en-v1.5, query path only (warm model cache, 25 queries, no batch) | 203 MB, 214 MB after queries | 237 MB | one query | 8 ms p50; 133 ms p95 (about 500-character questions); load 1.2 to 1.5 s |
| fastembed (ONNX) bge-small-en-v1.5 | 219 MB | 1288 MB after batch embedding | 600 chunks / one query | 322 s / 11 ms p50, 18 ms p95 |
| sentence-transformers (torch) bge-small-en-v1.5 | 536 MB | 923 MB | 600 chunks / one query | 155 s / 23 ms p50 |
| fastembed MiniLM-L6 cross-encoder | 201 MB | 1325 MB | rerank 20 chunks | 5.5 s p50, 6.1 s p95 |
| sentence-transformers MiniLM-L6 cross-encoder | 491 MB | 723 MB | rerank 20 chunks | 5.4 s p50, 6.2 s p95 |
| fastembed bge-reranker-base | 1423 MB | 2085 MB | rerank 20 chunks | 34 s p50 |
| sentence-transformers bge-reranker-base | 1792 MB | 2177 MB | rerank 20 chunks | 20 s p50 |

Conclusions:
- **No local reranker on Render free.** Even MiniLM-L6 needs about 5 s per query on one local thread, so about a minute at 0.1 CPU. `bge-reranker-base` does not fit in memory. Live reranking needs a hosted API (free tier to be verified), or reranking is measured offline in the ablation only.
- **Query embedding can run locally** with fastembed's ONNX bge-small, measured on the query path alone: 214 MB after 25 queries, 237 MB peak, 8 ms p50 and 133 ms p95 on one local thread (the slow tail is maximum-length questions). At 0.1 CPU expect roughly 0.1 to 1.5 s per query and about 15 s to load the model. Torch-based sentence-transformers does not fit (536 MB after load). Load times in the other rows include the first model download.
- **Constraints for the dense design:** corpus vectors come from the same fastembed model and version that embeds queries (not torch, even though it was faster for batches); the model is downloaded into the image at build time; ONNX threads are set to 1 explicitly; the embedder loads in the background with BM25 as fallback, so a slow load or out-of-memory error never takes the chat down.
- **No document embedding at runtime.** Batch embedding is slow and pushes the ONNX memory arena past 1 GB. Corpus vectors are computed offline and shipped with the image. For lab uploads, dense retrieval and the semantic chunker use a hosted embedding API or are shown on the preset documents only (D14 "Models in the lab").
- **Measured with the query model loaded (P1c, local, run as the image runs):** the server uses 240 MB with the model loaded (262 MB peak), reports hybrid about 1 s after start, and answers in 0.21 s to the first byte. Render's numbers are in the P1c deploy check below.

### P1a check (2026-12-03, commit 6cb99ab)

- Render shows the deploy for `6cb99ab` live at 11:54 IST, and the Events log has no out-of-memory restarts. `/health` returns 200 and a CORS question streams with citations from `cors.md`.
- Render's free plan does not show memory or CPU charts (they need a paid instance), so the deployed memory cannot be read from the dashboard. Measured locally instead (Windows working set, same code): the chat server uses 65 MB after start and a health check. Loading and chunking the 15-page arXiv PDF and the Wikipedia page in the same process raises it to 91 MB (95 MB peak). The chat path never imports the loaders, so the live service stays near the first figure until the Lab ships.
- Script: a throwaway spike, not committed. Rerun it the same way before any model change.

### P1c deploy check (2026-12-03, commit 55238cb)

- Render deployed `55238cb` in 52 s; the build log shows `BAAI/bge-small-en-v1.5 ready in /home/user/app/models (dim 384)`, so the model is baked into the image and the runtime loads it offline.
- `/health` reported `"retrieval": "bm25", "dense": "loading"` at 14:44:04 IST and `"retrieval": "hybrid"` by 14:44:11, so the deployed model reproduced the committed vectors (parity check). A question asked while it loaded was answered by BM25 in 0.34 s to the first byte.
- With hybrid on, three questions took 0.35 s, 0.78 s and 0.35 s to the first byte (1.3 to 1.6 s in total, including the Groq answer). A nonsense question (`asdf qwer zxcv`) returned no citations and no LLM answer in 0.42 s.
- Polled `/health` every minute for 15 minutes: `hybrid` throughout, and the Events log shows no restarts or out-of-memory events. Render free shows no memory chart, so this is the only memory signal; the local figure is 240 MB.

### Live URLs (P0 exit check, 2026-12-02)

- Frontend (Vercel Hobby, project `rag-eval-gate`): https://rag-eval-gate-ivory.vercel.app
- Backend (Render free): https://rag-eval-gate-h3ln.onrender.com
- Render `ALLOWED_ORIGIN`: `https://rag-eval-gate-ivory.vercel.app,http://localhost:3000`. Vercel preview URLs are not allowed by design.
- Browser check: the page reached "Server ready"; the three example questions, clicked back to back, each streamed an answer with highlighted cited sources linking to fastapi.tiangolo.com anchors; no 429 and no console errors.

## Switching to Qdrant Cloud (hosting phase, after P1e)

The Qdrant code is the same for the local folder and for Qdrant Cloud; the environment picks the target (`rag/qdrant_store.py`, `open_client`).

1. Owner: create a Qdrant Cloud account and a free cluster (1 GB RAM, 0.5 vCPU, 4 GB disk; suspended after a week without use, deleted after four weeks). Copy the cluster URL and create an API key.
2. On the laptop, set `QDRANT_URL` and `QDRANT_API_KEY` in `.env` (git-ignored; never on the command line), then run `python -m rag.qdrant_index --env-file .env`. Scripts read `.env` only when given `--env-file`, so a run without it stays local. The command uploads the committed chunks, the committed dense vectors and the `Qdrant/bm25` sparse vectors, then checks the point count and the parity of point 0. Rerunning is a no-op when the collection passes those checks; an interrupted upload is reported with exit code 1, and `--recreate` replaces the collection.
3. Check retrieval against the cluster: `python -m evals.run_retrieval --env-file .env --systems hybrid,qdrant-ours,qdrant-hybrid --split dev --out <scratch>/qdrant-cloud-dev.json`. The results' `settings.qdrant_target` must name the cluster host, not `local .qdrant`. Compare with `evals/results/qdrant-dev.json` question by question, allowing rank swaps among equal scores (the server's float32 scores and tie order are not yet verified against local mode).
4. Render (done in P1e part 3; rollout order matters):
   1. Owner adds `QDRANT_URL` and `QDRANT_API_KEY` as Render secrets. The running code ignores them.
   2. Push the code. The image installs the `qdrant` extra, and the backend reads dense vectors only from Qdrant (`backend/app.py`, `_retriever`). `RETRIEVAL` still defaults to `hybrid`, so `/health` shows `hybrid`, now from Qdrant.
   3. Owner sets `RETRIEVAL=dense` in the dashboard; `/health` shows `dense`. `render.yaml` deliberately does not carry `RETRIEVAL`, so a blueprint sync never changes it.
   - Behaviour: the store opens and the model loads in a background thread; BM25 answers until both are ready. A failed open at startup (cluster suspended, bad key) leaves dense off until the process restarts; Render's 15-minute idle spin-down restarts it, so there is no re-open loop. A failed or slow query (client timeout `QDRANT_TIMEOUT`, 5 s) is answered by BM25 and counted in `/health`. Each query logs `retrieval <mode> <ms> ms, <n> hits` (never the question), so Render's logs give the server-side latency.
   - Memory, measured locally (Windows working set, one ONNX thread, after load and 20 queries): BM25 only 54 MB; numpy hybrid 234 MB (peak 256); Qdrant Cloud dense or hybrid 270 MB (peak 291). qdrant-client adds about 36 MB, well inside Render's 512 MB.
   - Latency: the cluster is in AWS `ap-northeast-2` (Seoul) and the Render service in Oregon. From the laptop in India, search took 124 ms p50; from Oregon expect a similar round trip. A cluster in a US region would cut it; recreating the free cluster and rerunning `python -m rag.qdrant_index --env-file .env` takes seconds.
   - Live (2026-12-04): deploy `ad8f8a1` read dense from Qdrant with `/health` `hybrid`; after the owner set `RETRIEVAL=dense`, `/health` reports `dense`. The first live question logged `retrieval dense 435.8 ms, 4 hits`: query embedding on Render's 0.1 CPU plus the Oregon to Seoul round trip, one sample, measured right after a restart. The answer streamed with citations.
   - Rollback: `RETRIEVAL=hybrid` if dense alone answers worse (still Qdrant); `RETRIEVAL=bm25` or reverting the commit if Qdrant itself fails.
5. Keep-alive (done): `.github/workflows/qdrant-keepalive.yml` runs `python -m rag.qdrant_ping` daily (and on demand) on `master` with repository secrets `QDRANT_URL` and `QDRANT_API_KEY`; fork pull requests never see them. GitHub disables scheduled workflows after 60 days without repository activity; re-enable it in the Actions tab.

## Ingestion Lab (P1b)

`/lab` on the frontend calls four backend endpoints (`backend/lab.py`): `POST /lab/documents` (multipart field `file`) or `POST /lab/documents/url` (a link), then `POST /lab/documents/{id}/chunks` and `POST /lab/documents/{id}/search`. These endpoints call no language model, so loading, chunking and searching use no Groq quota. Asking the assistant about an uploaded document (`POST /query` with `document`) does call the model, and counts against the daily question cap.
- What is kept: the loaded document and up to four chunkings with their BM25 indexes, in this process's memory, for at most 60 minutes, at most 20 documents (oldest evicted first). A restart or the free instance sleeping drops them all; the page then asks for the file again.
- What is written: nothing by this code. Starlette spools a multipart upload over 1 MB to a temporary file for the length of the request and deletes it when the request ends. Logs record the loader, byte and character counts, section count and time, never the file name or text (a test checks this).
- Limits: 5 MB per file (rejected from `Content-Length` before the body is read), 50 PDF pages (counted before extraction), 300,000 characters of extracted text; per client, 5 uploads a minute and 50 a day (`LAB_UPLOADS_PER_MINUTE`, `LAB_UPLOADS_PER_DAY`) and 60 chunk or search calls a minute (`LAB_CALLS_PER_MINUTE`), all separate from the chat's limits.
- Memory, measured on Render after the deploy (2026-12-05): about 336 MB idle of a 537 MB (512 MiB) limit, so about 200 MB of headroom; three 300,000-character markdown documents, each chunked at fixed 16 and 64 tokens, raised it to 363 MB (about 9 MB per document). Each chunking took 1.2 to 2.7 s. At that rate about 20 large documents fill the headroom, roughly the 20-document cap; with four small-size chunkings per document (extrapolated, not measured) fewer than 10 could; lower `MAX_SESSIONS` or `CHUNKINGS_PER_SESSION` if restarts appear.
- Links (`backend/url_fetch.py`): http or https on ports 80 and 443, no user name in the URL; every address the host resolves to must be public, the connection goes to a checked address, and each of at most 3 redirects is checked again; at most 2 MB, uncompressed, within one 10-second deadline. Links count against the upload limits, plus 200 a day across all visitors (`LAB_URLS_PER_DAY`) and 2 at a time. The link, its host and its text are never logged. Accepted gap: the name lookup is bounded by the operating system's timeout, not by the deadline.
- Not yet (D19): Turnstile, a parse-time limit, a memory cap, dense retrieval.
- Needs `python-multipart` (pinned in `constraints.txt`): FastAPI cannot parse uploads without it.

## Stored feedback (P5)

- **What:** only when a visitor clicks a thumb: the rating, the question after `rag/redact.py` (emails, phone numbers, long digit runs, public IPv4 addresses and key-shaped tokens replaced; best effort, names pass through), the answer (redacted the same way), the retrieved and cited sections, the retrieval mode, the model, the deployed commit (`RENDER_GIT_COMMIT`) and a UTC timestamp. No IP address, no cookie, no free text from the client: `/feedback` takes an answer id and a rating, and the server stores its own record of that answer. The page says what a rating sends.
- **Where:** Qdrant Cloud, collection `feedback-v1` (payload only, point id = answer id, so a second click replaces the first). Without `QDRANT_URL` ratings stay in memory and are lost on restart.
- **Limits:** 10 ratings a minute and 20 a day per client, 200 a day in total (`FEEDBACK_PER_MINUTE`, `FEEDBACK_PER_IP_PER_DAY`, `FEEDBACK_DAILY_CAP`; unknown ids are refused before the daily limits count), separate from the answer quota. An answer can be rated for 30 minutes and only while the process runs (500 most recent answers); after a Render restart the page says the rating could not be recorded.
- **Logs:** Render logs show only `feedback stored (rating=up|down)`, never the question.
- **Exports:** `python -m evals.promote_failure` copies thumbs-down records to `evals/golden/candidates.jsonl` on the owner's machine. That file is git-ignored and never committed; delete it along with the collection.
- **Delete:** drop the collection (Qdrant Cloud console, or `client.delete_collection("feedback-v1")`); it is recreated empty on the next rating. A single rating can be deleted by its answer id.

## Observability

Every question writes one log line (`backend/observe.py`): status, a request id (also the `X-Request-ID` response header), access level (public or staff), source (documentation or an upload), retrieval mode (`whole` when an attached document was sent entire), passages found and cited, time to retrieval, to the first token and in total, and the token usage Groq reports. Refused questions write their reason. No question, answer, link or address is recorded.

FastAPI's built-in OpenTelemetry support adds HTTP spans and metrics, and the app adds `rag.retrieve` and `rag.generate` spans. Nothing is exported until these environment variables are set on the host:

```text
FASTAPI_OTEL_AUTO_CONFIGURE=true
OTEL_EXPORTER_OTLP_ENDPOINT=<the collector's OTLP/HTTP base address>
OTEL_EXPORTER_OTLP_HEADERS=<its authorization header>
```

Langfuse accepts OTLP at `https://cloud.langfuse.com/api/public/otel` with `Authorization=Basic <base64 of public_key:secret_key>`; set `OTEL_METRICS_EXPORTER=none` too, as it takes traces. That has been read in its documentation, not tried: it needs an account. The export path was checked against a local stand-in collector.

Two defaults are changed for privacy. FastAPI's log records carry exception messages, so they are off. Its spans carry the request path, which in the Lab holds the session id that guards a document, so only `/query`, `/feedback`, `/lab/documents` and `/lab/documents/url` are traced, and none with a query string.

## Sign-in (optional, D27)

Off by default. The backend turns it on when `AUTH_ISSUER` and `AUTH_AUDIENCE` are set; the site shows its sign-in button when the three `NEXT_PUBLIC_AUTH_*` values were set at build time. All of these are public identifiers, not secrets. The site uses no client secret.

| Where | Name | Value |
|---|---|---|
| Render | `AUTH_ISSUER` | the `issuer` field of `https://<domain>/.well-known/openid-configuration`, copied exactly |
| Render | `AUTH_AUDIENCE` | the API identifier |
| Vercel | `NEXT_PUBLIC_AUTH_ISSUER` | the same issuer |
| Vercel | `NEXT_PUBLIC_AUTH_CLIENT_ID` | the application's client id |
| Vercel | `NEXT_PUBLIC_AUTH_AUDIENCE` | the same API identifier |

`AUTH_JWKS_URL`, `AUTH_ROLE_CLAIM` and `AUTH_STAFF_ROLE` have defaults: the issuer's `/.well-known/jwks.json`, `https://rag-eval-gate/roles` and `staff`.

Steps in Auth0 (the account is the owner's to create). The dashboard names below were not checked against its current screens.

1. Create an application of type "Single Page Application". Set Allowed Callback URLs, Allowed Logout URLs and Allowed Web Origins to `https://rag-eval-gate-ivory.vercel.app/` (the web origin without the slash).
2. Create an API with an identifier such as `https://rag-eval-gate-api`, signing with RS256. A short token lifetime (one hour or less) limits how long a removed role keeps working.
3. Create a post-login Action and add it to the login flow:

```js
exports.onExecutePostLogin = async (event, api) => {
  const roles = event.user.app_metadata && event.user.app_metadata.roles;
  if (roles) api.accessToken.setCustomClaim("https://rag-eval-gate/roles", roles);
};
```

4. Create your user and set its `app_metadata` to `{"roles": ["staff"]}`. Keep the role in `app_metadata`, which the user cannot edit, never in `user_metadata`. A person who signs up without the role sees public documents only; turning public sign-up off is optional tidiness.
5. Add the values above on Render and Vercel, then redeploy both.
6. Check: sign in on the live site, expect "Staff access", and ask "What must never be logged at Lanternfish?". Sign out and ask again; no handbook source may appear.

Preview deployments are not registered addresses, so sign-in works on the production site only. If the provider publishes no logout endpoint, "Sign out" forgets the token but the provider's own session remains. Editing a handbook file needs `python -m rag.build_internal`; a test fails if the committed chunks are stale.

The flow was run locally against a stand-in provider. It has not been run against Auth0.

## Updating the corpus (D28)

`python -m evals.update_corpus --latest` compares the pinned FastAPI docs with the newest commit and changes nothing: pages and chunks that differ, the new vector collection name, and the gold labels that would break or need rereading. The `corpus-watch` workflow runs it weekly and puts the report in the job summary.

Moving to a new commit (`--sha <hash> --write`) is a release, in this order:

1. Do the steps the report lists under "To apply" on a branch. Some need hand labels or API quota.
2. Before merging, upload the new collection: `python -m rag.qdrant_index --env-file .env`. This changes the live Qdrant cluster, so the owner says yes first. The command checks the count and parity. The collection is named after the chunk digest, so the one being served is not touched.
3. Merge. Render deploys and opens the new collection. `/health` must report `dense`.
4. If the merge goes first, the new collection is missing: search falls back to BM25 and `/health` says why. The site is degraded, not down.
5. Rollback is reverting the commit; the old collection is still there.
6. Delete the old collection only with the owner's yes; it cannot be undone.

## Uptime probe (D29)

`.github/workflows/uptime.yml` runs `python -m deploy.probe <backend> <site>` every six hours and on request. A cold start was measured at 45 seconds to dense retrieval (2026-12-11). Each probe keeps the instance up for about a quarter of an hour, about 35 of the 750 free hours a month. A failed run appears in the Actions tab and is notified according to the repository owner's GitHub settings. GitHub disables schedules after 60 days without repository activity.
