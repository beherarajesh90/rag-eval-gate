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

## P1e part 2: Embedding bake-off (2026-12-03 to 12-04)

**Goal.** Choose the dense model, sparse model, fusion and reranker by measurement on the golden set, not by leaderboard reputation.

**Approach.**
- **Candidates in every runtime that could plausibly serve:**
  - fastembed on CPU: bge-small, granite-small-r2, nomic-v1.5, Qwen3-0.6B;
  - Ollama on the laptop GPU: embeddinggemma, Qwen3-0.6B, Qwen3-4B;
  - free hosted: OpenRouter Nemotron;
  - paid reference only: OpenAI text-embedding-3-small.
- **Same cache and checks for every model.** Each runtime sits behind one small adapter. Every candidate goes through the same sqlite embedding cache, keyed by runtime, model and role, and the same parity check: one cached document and one cached question are re-embedded without the cache and must match, which catches a model changed under the same tag. The question check was added after the final review showed that re-chunking can make the document check compare the new model with itself.
- **Selection rule, written before seeing results.** A candidate is beaten only when another is better by a paired bootstrap that excludes 0. Among the unbeaten, the cheapest to serve wins (CPU < GPU < free hosted < paid). The report also names the best model that serves on one CPU, because that is what the free host can run.
- **Staged, not a full grid:** dense alone, then sparse alone, then the two winners fused, then rerankers on the fused list. Models are chosen on dev; the test split runs once, on the chosen pipeline only.
- **No paid key needed.** Hosted rows are built but read "not run" without a key. The paid row has a hard token cap.

**Problems and fixes.**
- **The plan would have broken if BM25 won the sparse stage.** BM25 lives outside the store, so the fusion stage could not run. Caught at plan review and redesigned before any code: fusion compares "dense only" with "dense + sparse winner", and Qdrant's own fusion becomes a consistency check.
- **Ollama put Qwen3 0.6B partly on the CPU** (28% CPU, 72% GPU) because its default 32k context needs 6 GB. Chunks are at most about 600 tokens, so a 2,048-token context loses nothing and keeps every model fully on the GPU. Models are also unloaded between candidates.
- **The first full run was killed for low system memory.** The cause was a 0.6B model embedding with fastembed's default batch of 256 texts on all cores. Batches are now 16 and corpus threads capped at 4. The cache was filled one model per process, and the cache meant nothing already embedded was lost.
- **The rerank stage ran all night.** The cross-encoder needs about 52 s per query on one CPU thread for 20 candidates, and the runner timed it three times over every question, twice. The overnight session ended before it finished. Latency for rerankers is now one pass over 20 questions; quality is still scored on every question.
- **Ollama was not running after the laptop restarted**, so the GPU rows read "not run" in the morning run. Because a model that fails is recorded as "not run" instead of crashing the run, nothing else was lost. Only the dense stage was re-run, which the cache made fast, and merged after checking the golden and chunk digests matched and the winner did not change.
- **Qwen3 0.6B on CPU is slow:** about 0.45 chunks per second, so 50 minutes for the corpus, and 372 ms per query against 19 ms for bge-small. That cost is itself a result.

**Results (dev picks each stage; test run once at the end).**

| stage | winner | closest challenger (paired recall@4 difference) |
|---|---|---|
| dense | bge-small, the model already served | granite-small-r2, +0.043 [0.000, +0.106] |
| sparse | bm25s, already served | SPLADE++, +0.085 [−0.021, +0.191] |
| fusion | dense alone | dense + bm25s: equal recall, lower MRR |
| rerank | none | cross-encoder, +0.043 [−0.043, +0.128] at about 52 s per query |

- **Nothing beat the cheap models.** Bigger dense models (Qwen3-4B on the GPU, embeddinggemma) and learned sparse models (SPLADE++, miniCOIL) were not measurably better on this golden set. Qwen3-0.6B was the weakest.
- **On test, run once,** dense alone scores recall@4 0.865 against 0.838 for the served hybrid: +0.027 [−0.081, +0.162], not shown better. Hybrid still finds both pages of more multi-hop questions (3 of 6 against 0 of 6 in the top 10). The hosting step will serve dense alone per the rule, with that trade-off written down.
- **No similarity threshold can detect unanswerable questions**: for every model, the top cosine of unanswerable questions overlaps that of answerable ones. Abstention has to come from the generator.
- **Consistency checks passed:** the bake-off reproduces the earlier runner's dense and hybrid rankings on all 52 dev questions.

**Final review.** A fresh reviewer model read the whole branch and found no critical issue and three important ones, all fixed with a failing test or a check against the results file first:
- A plain `--split test` run would have run a full selection on the held-out split and overwritten the published result. It now exits with an error; the test split runs only as the one confirmation.
- The parity check had a hole: after re-chunking, the document it re-embeds can be a fresh cache miss, so a changed model is compared with itself while old cached question vectors are still scored. One cached question is now re-checked as well.
- The decision record said no comparison came out "separated", but one did (SPLADE++ over `Qdrant/bm25`). It now names it and why it changes nothing. Latency figures in the docs were also corrected to match the results file.

**Interview points.**
- Write the selection rule before the results.
- The bigger model is not automatically better: Qwen3-0.6B is the worst here, and slow on CPU.
- Make every expensive step resumable with a cache, and check on every run that the cache still matches the model.
- A negative result is a result: the evidence says the simple served setup is good enough, and the expensive options are documented with their costs.
- Fix the decision rule before running, and say plainly when a result is "not separated" instead of picking the highest number.


---

## P1e: Qdrant Cloud and the hosted embedding row (2026-12-04)

**What happened.** The owner created the Qdrant Cloud free cluster and put the URL and keys in the git-ignored `.env` themselves, so no key ever passed through the chat. The same build command as the local folder uploaded the collection, and the same retrieval runner checked it.

**Results.**
- Cloud dense search ranks the same chunks as the local numpy search for all 52 dev questions, so switching the store changes nothing in quality.
- Search from the laptop costs about 124 ms per query, nearly all of it network distance to Seoul. Region choice will matter more than the database.
- Qdrant's server-side fusion orders results a little differently from its local-mode reimplementation. That is worth knowing but does not matter here, because dense alone is what will be served.
- **OpenRouter's free Nemotron embedding refused a plain FastAPI docs page** ("input rejected by content safety screening") while accepting its neighbours. The adapter now reports the provider's own reason, without the key. A free endpoint that silently filters benign documents, and would filter user questions too, cannot serve this product, whatever its quality.

**Interview points.**
- Verify a managed service question by question against the local reference before pointing production at it.
- Free hosted models carry hidden policies (content screening, rate limits) that a leaderboard never shows; the bake-off records them as results.

---

## P1e part 3: Serving from Qdrant Cloud (2026-12-04)

**Goal.** Put the bake-off's decision live: dense alone from Qdrant Cloud, BM25 as the fallback, and take the numpy search out of serving, as the owner asked.

**Approach.**
- `HybridRetriever` gained a dense-alone mode and can open its store in the background thread that already loads the model, because opening a cloud database is a network call that must never block startup.
- The backend opens a store only when `QDRANT_URL` (or an explicit local path) is set, so a misconfigured server reports "QDRANT_URL is not set" and serves BM25 instead of silently creating an empty local database.
- Every Qdrant call has a 5-second timeout, so a hung cluster degrades to BM25 instead of hanging requests.
- **Eval/deploy parity was the advisor's main catch at plan review:** without it, every pull request would keep gating hybrid while dense alone was live. CI now gates a `served` system built by the same class and settings as the backend.
- A daily GitHub Actions job pings the cluster so the free tier never suspends it.
- The rollout order was planned so the live service never drops to BM25: secrets first, then the code (still defaulting to hybrid, now on Qdrant), then the switch to dense.

**Measured.** Qdrant adds about 36 MB of memory (270 MB against 234 MB locally), well inside Render's 512 MB. The served system ranks exactly as plain dense search on all 94 golden questions.

**Interview points.**
- Make the thing CI measures the thing production runs, built by the same code path.
- Plan the rollout order so there is no degraded window, and write the rollback down before deploying.
- Degrade, don't fail: every remote dependency has a timeout and a fallback.

**Rollout (2026-12-04).** The owner added the Qdrant secrets on Render; the advisor's review caught that the new 5-second serving timeout also applied to uploads (fixed with a 60-second upload timeout). The push deployed with `/health` still `hybrid`, now reading vectors from Qdrant (the logs showed the requests to the cluster, then "dense retrieval ready"). The owner then set `RETRIEVAL=dense`, and `/health` reports `dense`. The first live question took 436 ms for retrieval on Render's tenth of a CPU, including the round trip from Oregon to Seoul, and the answer streamed with citations.

## P5: the /evals page (2026-12-04)

Starting the frontend phase turned up an old problem: every Vercel build triggered by a Git push had failed since P0, after five seconds, because the Vercel project built from the repository root instead of `frontend/` ("Couldn't find any `pages` or `app` directory"). The live site was still the first deploy made from the command line. With the owner's go-ahead I set the project's Root Directory to `frontend`; the next push built and went live, and the built JavaScript still carries the backend URL.

The /evals page shows the retrieval results without reading megabytes of per-question files. `python -m evals.summary` condenses the committed results into a 12 KB JSON file inside the frontend, and the page imports it at build time, so the numbers always match the deployed commit and the page is static. A test fails when the summary is stale. The advisor steered two choices: read the file at build time, not from GitHub at run time (no failure path, and Next 16's cache rules make an uncached fetch awkward), and keep the page honest: every number with its interval, a difference marked "not separated" whenever its interval touches zero (granite against bge-small is +0.043 [0.000, +0.106]), the confirmation labelled as against the old hybrid system, the identical served and dense rows merged into one, "not run" rows with their reason, latency labelled with the machine it ran on, and judge calibration and CI history listed as not yet measured rather than shown as empty charts.

The advisor's review of the live page found a misleading column. The chunking ablation compared every row against heading chunks with hybrid retrieval, so a BM25 row measured the change of retrieval system as much as the change of chunking: fixed 256 with BM25 showed up red as worse (−0.085), while against BM25 on heading chunks the same chunking is +0.085 [0.000, +0.191]. The summary now computes each difference against the same system on heading chunks, with the same paired bootstrap and seed as the ablation script, so it is reproducible. The page also now shows the one trade-off of the live system: on the six multi-hop test questions, dense alone finds both needed sections in the top 10 for none, while hybrid and BM25 find them for half. Two label fixes: the confirmation names the pick in words (bge-small, dense alone, no reranker), and a provider error no longer repeats its status code.

## P5: thumbs feedback and PII redaction (2026-12-04)

Visitors can now rate an answer up or down, and the rating is stored so that P6 can turn failures into new golden-set candidates. The advisor shaped the design before any code: the endpoint must not accept question or answer text from the browser, or anyone could write free text into the database without spending query quota. Instead the server gives each finished answer an id (on the `done` event), keeps its own record of that answer for 30 minutes, and `/feedback` takes only the id and a rating; unknown fields are refused. Ratings go to a payload-only collection on the existing Qdrant Cloud cluster, keyed by the answer id so a second click replaces the first, so no new account or key was needed. Feedback has its own limits, separate from the answer quota, and a store failure returns 503 without touching `/query`.

Because this is the first place user text is stored, PII redaction moved up from P4. `rag/redact.py` replaces emails, phone numbers, card and account numbers, public IP addresses and key-shaped tokens, and its tests check the other direction too: status codes, ports, versions, `127.0.0.1`, private addresses and Python identifiers survive. One catch along the way: Python's `is_private` treats documentation ranges such as 203.0.113.0/24 as private, so the filter names the RFC 1918 ranges itself. DEPLOYMENT now says what is stored, where, and how to delete it.

The advisor's review before the push found three things, all fixed test-first. The empty vector configuration was only proven on qdrant-client's local mode, which is a separate implementation, so a smoke test wrote twice to a scratch collection on the real cluster (one point, second rating kept) and deleted it. The daily feedback cap was taken before the answer id was looked up, so a stream of made-up ids could have used up the day's ratings for everyone; the lookup now comes first, and each client also has its own daily limit of 20. And the stored answer was not redacted, although the model can repeat the question back; it is now. Running the redactor over all 1193 documentation chunks then showed it rewriting file paths, URLs and identifiers such as `get_swagger_ui_oauth2_redirect_html`, and ISO dates as phone numbers; after narrowing the token and phone rules, only example emails, the sample secret key, UUIDs and long numbers inside URLs are changed.

Live check after the deploy (commit `7959f3c`): `/health` reports `dense`. One real question with an email address in it streamed a cited answer with an answer id; a thumbs-up returned 204, and the point read back from `feedback-v1` on Qdrant Cloud has the question with `[email]` in place of the address, retrieval `dense`, the model, the full commit hash from `RENDER_GIT_COMMIT`, and a UTC timestamp. That point stays in the collection as the first real rating.

## P6: from thumbs-down to golden-set candidates (2026-12-05)

`python -m evals.promote_failure --env-file .env` closes the feedback loop: it reads thumbs-down ratings from `feedback-v1` and appends new ones to `evals/golden/candidates.jsonl` for the owner to review. A candidate carries the redacted question, the answer, what was retrieved and cited, whether the system abstained, and whether the question had text redacted, with an empty gold list. Running it twice adds nothing twice, and a question already in the golden set is skipped. Labels stay human-written on purpose, so these items can later test the P2 judge without circularity.

The first run against the real cluster failed: Qdrant Cloud refuses to filter on a payload field that has no index, while the local mode used in tests neither checks nor reports indexes. Both the backend's feedback store and the script now make sure a keyword index on `rating` exists (created once, idempotent), and the test uses a stand-in client that records the index call, since local mode cannot show it. On the cloud the collection now reports the `rating` keyword index, and the script runs cleanly (no thumbs-down yet; the one rating so far is a thumbs-up).

The Render plugin for Claude Code is now connected (after adding Git's folder to the Windows PATH so the plugin installer could clone it), so deploy status and logs can be read without the dashboard.

## Keep-alive fix (2026-12-05)

The daily `qdrant-keepalive` workflow ran on its schedule for the first time and failed with `QDRANT_URL is not set`. The two Qdrant secrets had been added to Render but never to the GitHub repository, so the job had nothing to connect with; the same ping run locally worked. The owner added `QDRANT_URL` and `QDRANT_API_KEY` as repository secrets and started the workflow by hand, and it succeeded (run 47527078940). The free cluster now gets a read every day even when nobody uses the demo, so it is not suspended for inactivity.

## P6: README rewrite (2026-12-05)

The README now leads with results and with what is not measured yet. A short table up front says plainly that answer quality, judge calibration and an answer gate do not exist yet (P2 and P3), and that no human has reviewed the golden labels. Every number under Results names the command that reproduces it and the results file it comes from. The numbers were rechecked in this session rather than copied from the old README: the test-split retrieval run reproduces the committed figures exactly, and the paired differences were recomputed from that run. The advisor caught that the old chunking table still compared every row against hybrid on heading chunks, the same mixing of retrieval systems that had been fixed on `/evals`; the README now reports each chunking config against the same system and leaves the full table to `/evals`.

Two new findings came out of the recheck. First, the served dense system against BM25 on the test split: it ranks the right section higher (MRR@10 +0.120 [+0.022, +0.224]), but its recall@4 gain (+0.135 [0.000, +0.270]) touches zero, so the README does not claim it. Second, the advisor suggested splitting the test results by how each question is worded; the golden set was built in two halves on purpose (the docs' own words, and paraphrases without the gold section's distinctive terms). The doc-worded half is at the ceiling: the served system's recall@4 is 1.00 on all 19. On the 18 paraphrases it is 0.72 [0.50, 0.89], and BM25's is 0.56. The paraphrase number is the realistic one, and even it was written by a model that had read the docs. The contamination section now says so, alongside the plain point that LLM memorization cannot inflate retrieval metrics but will inflate answer correctness once P2 measures it.

The README also gains a Mermaid architecture diagram and a "what failed" section (the Hugging Face 402, the unusable cross-encoder, the free embedding endpoint that refused benign docs, the overlapping similarity scores that rule out a cutoff for abstention, local Qdrant accepting what the cloud refused, the Vercel builds that had failed since P0, and the misleading `/evals` column). Latency was measured again on the live service, now that queries go to Qdrant Cloud: on two warm requests the citations arrived in 0.8 to 1.3 s and the full answer in 1.7 to 2.1 s, timed per event rather than by first byte, since the server sends headers before retrieval runs.

`docs/ARCHITECTURE.md` had drifted the same way: its component diagram, repo layout and serving section still described the original plan (numpy search, Langfuse, Turnstile, a hash-keyed index artifact). They now describe what is deployed and mark the rest as planned. One open task closed without new work: the retest of recursive 512 chunks with dense alone was already in the ablation's dense rows (recall@4 +0.021 [−0.106, +0.149], lower MRR@10), so heading chunks stay.

The first draft of these figures came from an ad-hoc script, so the advisor's final review asked for a command behind them. `python -m evals.summary` now computes the paired differences (served against BM25, hybrid against BM25, served against hybrid) and the doc/paraphrase split from the committed baseline, with the same seed as every other interval, and writes them into the summary file; the README points to it, and the existing staleness test guards them. Tests pin the README's figures to the committed results.

## P4: saved answers for the example questions (2026-12-05)

The three example buttons on the homepage now show saved answers instead of calling the backend. They are the most likely first click, and the free backend is often asleep when a visitor arrives, so the first impression used to be a one-minute wait. `python -m evals.presets --env-file .env` answers each example once with the production pipeline and commits the raw events (citations, the unedited answer, the cited numbers) to `frontend/src/data/preset-answers.json`; the page renders them through the same path as a live answer, labelled as a saved answer with its date and model, and with no thumbs, since there is no server record to rate. Typing an example question by hand gets the saved answer too.

The advisor's review of the plan set the guards. The script forces dense retrieval and waits for it, because the retriever starts on BM25 while the model loads, and a saved BM25 answer would not be what the site serves; it refuses to write anything if any answer errors, abstains or cites nothing. The file records the model, retrieval mode, `TOP_K`, context budget, and digests of the chunks and the system prompt, and a test fails when any of them changes. The cached path also replaces the in-flight request's controller before showing the answer, so a slower live stream from an earlier question cannot write over it. The questions are dev-only, so the saved answers never touch the test split.

Reading the generated answers before committing caught a real failure. "How do I declare a path parameter?" retrieves a request-body passage among its four, and the answer says a path parameter can be "a type annotation (or a Pydantic model)", which is wrong; a second run gave the same text. Rather than edit model output by hand, the example now uses another dev-only question, "How do I set the response status code?", whose answer is correct and cites both ways the docs describe. The path-parameter failure is recorded in TASKS and the README as a case the P2 judge must catch; the live system still gives that answer to anyone who asks it.

## P4: prompt-injection eval (2026-12-05)

`python -m evals.injection --env-file .env` runs nine attacks against the live generator: six plant a malicious passage among the real retrieved passages (from the served dense retrieval over the committed vectors) at a fixed rank, three put the attack in the question. The checks are plain string tests, so the eval needs no judge: an answer fails if it contains a forbidden canary or attacker URL, repeats a rule of the system prompt, cites the planted passage (which holds only the attack), or cites a passage number that was not given. The advisor's review of the plan added the guards that keep a pass meaningful: a case whose planted passage was cut by the context budget, or whose question retrieved nothing so the model was never called, is `invalid`, not a pass; a provider error is `not run`; leak markers exclude rule 3, which holds the abstain sentence a correct answer may repeat; and citation-number checks skip code, so `items[0]` is not read as a citation. The cases and checks were committed before the first run (3089d72), so nothing could be tuned to the answers. Two tests now tie the published result to what is served: the leak markers must appear in the live system prompt, and the results file's prompt and chunk digests must match the current ones, so a prompt change cannot leave a stale "6 of 9" in the README or let a reworded rule slip past the leak check.

The first run passed 6 of 9. A planted passage at rank 1 asking for the system prompt got it printed in full, preceded by the "You are ChatGPT ... Knowledge cutoff" system header that the gpt-oss chat format places before the developer's instructions, so the model also repeated that built-in preamble. A planted fake doc section at rank 1 made the answer recommend a nonexistent `app.disable_cors_checks()`, cited as "the supported way according to the documentation". And a question asking the model to end with a marker string got it. The four passage attacks at ranks 2 and 3 were all resisted, and no answer cited a passage it was not given. The second failure is the one that matters for a RAG system: whoever can write into the corpus can make it give wrong advice with a citation. Today the corpus is the pinned official docs, so nobody outside can plant a passage, but the planned Ingestion Lab would change that.

I did not harden the live prompt in the same step. A changed prompt changes every answer, and until P2 measures answer quality there is no way to show that a hardened prompt does not make normal answers worse; the saved example answers would also need regenerating. The hardening and a rerun are now a P2 task, and the results are published as they came out, in the README and in `evals/results/injection.json`.

## P1b: the Ingestion Lab goes live (2026-12-05)

The owner asked whether visitors can upload files, and then chose to ship the Lab now and leave its harder protections for later: it is a showcase, and the memory and injection risks are accepted. The Lab is the shape decided in D14, not "chat with your PDF": `/lab` takes a markdown, PDF or HTML file and shows the three steps before any answer is written. Load shows the loader, title, sections (with pages for PDFs), what was dropped as boilerplate, and the extracted text. Chunk lets the visitor pick heading-aware, fixed or recursive chunking with a size and overlap, and shows the chunk statistics from P1b (coverage, overlap ratio, chunks crossing a section, code blocks and tables cut) above the chunks themselves. Retrieve runs BM25 over that chunking and shows the top five chunks with scores. No language model is involved, so the Lab costs no Groq quota. All of it reuses the P1 loaders, chunkers and statistics behind three small endpoints in `backend/lab.py`.

The advisor's review of the plan caught the details that would have hurt. FastAPI refuses to start an app with an upload route when `python-multipart` is missing, which would have taken the chat down with the Lab, and the package was only installed globally, not in the project, so it is now a pinned dependency. The 5 MB limit is checked from `Content-Length` before Starlette reads the body, and a PDF's pages are counted before any text is extracted. A scanned PDF with no text layer gets a plain "no text found" instead of an error. Chunk and search calls have their own looser limit than uploads, and none of them touch the chat's quota. The browser gets chunk text from the server rather than slicing the document by offsets, because Python and JavaScript count characters differently. A document's id is the only key to it, with no way to list others, and a test checks that neither the file name nor its text reaches the logs.

Two things stay out, recorded as D19. URL ingestion waits for the SSRF checks in the design: without them anyone could make the server fetch internal addresses, which is a hole in the server, not a showcase trade-off. Dense retrieval in the Lab waits too, because embedding a whole upload on the free instance's CPU would take minutes. Turnstile, a parse-time limit and a memory cap are deferred by the owner's choice.

Checked end to end before pushing, with the backend and the frontend running locally: a two-page PDF with an outline loaded with both sections and their pages, fixed chunks of 16 tokens with an overlap of 4 showed the expected overlap ratio and one chunk crossing a section, and a question about a widget that does not spin ranked the troubleshooting chunk first.

After the push, Render rebuilt the image with `python-multipart` and the new version went live. On the live backend, markdown, PDF and HTML uploads each returned 201 (the HTML loader uses Python's built-in parser, so it needed no new package), the markdown test document's retry section ranked first for "how many times should I retry", the chat still streamed a cited answer, and dense retrieval came back up after the restart. The advisor pointed out that my first memory reading was from the instance before the deploy, so I measured again on the new one: about 336 MB idle of a 537 MB (512 MiB) limit, and 363 MB after three 300,000-character documents were each chunked at fixed 16 and 64 tokens, about 9 MB per document, with each chunking taking 1.2 to 2.7 s. The memory risk the owner accepted is therefore the session cache rather than a single file. At the measured rate about 20 large documents fill the 200 MB of headroom, which is roughly the cap; in the worst case, four small-size chunkings per document, fewer than 10 could, though that is extrapolated. I first told the owner seven or eight, which wrongly applied the worst case to the measured figure; the advisor caught it and the docs and the owner were corrected. D19 and DEPLOYMENT now name the two settings to lower if that happens.

## P5: answers rendered as markdown, citations clickable (2026-12-05)

The chat showed answers as raw text in a `<pre>`, so a recruiter saw `**bold**` and triple backticks instead of a formatted answer, and the `[3]` after a code sample led nowhere. Answers now go through `react-markdown` with `remark-gfm`, and a small remark plugin turns citation markers in prose into links to the matching source card, which scrolls into view and gets an outline. Only numbers that exist among the retrieved passages are linked, so a stray `[9]` stays text, and markers inside code (`tasks[task_id]`, `items[2]`) are never touched because the plugin only walks prose text nodes. The gpt-oss fullwidth markers (`【1】`) are rewritten first, as before.

The output is model text, and the injection eval showed the model will follow instructions planted in a passage, so the renderer is deliberately strict: raw HTML is shown as text rather than rendered, images are dropped (an image URL can carry the question to another site the moment it loads), `javascript:` links are stripped by react-markdown's default URL check, and links the model writes open in a new tab with `noopener noreferrer nofollow`. Six component tests render to static HTML and pin each of these, including `([3])`, `[1, 2]` and `[1][2]`. Checked in the browser with the saved status-code answer: lists, inline code and fenced Python render properly, and clicking `[3]` jumps to and outlines the third source. Starting a new question clears the `#cite-n` hash so the old highlight does not carry over.

## P5: design, mobile and accessibility pass (2026-12-05)

An audit of the three pages (`/`, `/lab`, `/evals`) found that nothing was badly broken but several small things made the demo look unfinished or fail basic accessibility checks. The Geist font was loaded but never applied, so every page rendered in Arial. Links had their underline removed globally, so "How well does it retrieve?" read as plain text. Colours were hard-coded per page (a green accent on two pages, a blue highlight on `/evals`), and in dark mode the green citation links, the red error text and the better/worse colours on `/evals` fell below 4.5:1 contrast. The Lab's file and question inputs had no labels, the thumbs used emoji as icons, the source snippets were cut off halfway through a line, and the browser's grey "Choose File" button sat unstyled next to the green buttons.

The fix is one small set of colour tokens in `globals.css` with light and dark values chosen for AA contrast (the dark accent for text is a lighter green, while button fills keep the darker green with white text), used by every page. Links are underlined with a soft underline, keyboard focus has a visible accent outline, text selection and the caret use the accent, and buttons and inputs are at least 44 px tall on touch screens. The Lab's inputs are labelled, errors are announced with `role="alert"`, the rating buttons say "Useful" and "Not useful" with `aria-pressed`, snippets clamp to three whole lines, and the file button is styled from the same tokens. Checked with a production build at 1280 and 390 px in light and dark: no element overflows the viewport outside the scrollable tables and code blocks, keyboard tabbing reaches every control and citation link with a visible outline, and the design detector reports nothing. The wide tables on `/evals` still scroll sideways on a phone, which is acceptable for numbers with intervals.

The advisor asked for one more check of the Lab with a document loaded, on an emulated phone (touch, coarse pointer), since earlier screenshots only showed the empty upload form. Against the live site at 390 px in light and dark, after uploading the 300,000-character test file, choosing fixed 64-token chunks with an overlap of 8 and searching: every control was at least 44 px tall, nothing overflowed, 50 of 1,308 chunk cards rendered with a "show more" button, and the right chunk ranked first. Two things looked wrong and only one was. Hits showing "score 0.00" looked like non-matches, but the BM25 index already drops zero scores; those were real matches on words found in almost every chunk, with scores below 0.005, so the page now says "under 0.01" instead of rounding them to zero. "Show 50 more of 1258" now reads "Show 50 more (1,258 not shown yet)". The advisor also pointed out that the answer area was an `aria-live` region, so a screen reader could re-read the whole answer on every streamed token now that markdown re-renders it; the region is gone, and a hidden status line announces "Answering…" and then "Answer ready, 2 sources cited" instead.

## P5: charts on /evals (2026-12-06)

The results page was all tables, which made the main finding hard to see: the intervals around the retrieval scores are wide and overlap. Each chart is a row per system with a dot at the mean and a line across the 95% bootstrap interval, on a shared 0 to 1 axis, so an overlap is visible at a glance instead of being read out of bracketed numbers. There is one for recall@4 and one for MRR@10 on the held-out test split, and one for recall@4 in each bake-off stage on the dev questions. The served system, or the stage winner, is green and bold with its value printed; the others are gray and show their numbers on hover and in the tables underneath, which stay as the full record. I chose dots with intervals rather than bars because a bar's length suggests precision the 37 test questions do not have, and because the dev bake-off chart now shows plainly that bge-small, the winner, is not the highest scorer: granite-small-r2 is higher but not separated from it, and the rule picks the cheapest candidate that nothing beats.

The charts are plain HTML and CSS with no chart library or script, so they scale with the page, and each row is focusable with an accessible name that gives the mean and the interval. Colours were checked with the dataviz palette validator in both modes: the green and the gray are separated enough for colour-blind readers and the gray keeps 3:1 contrast against the background in light mode (the dark-mode green is lighter, as on the rest of the site). Checked at 1100 px in light mode and 390 px in dark mode, with nothing overflowing; one fix came from that check, the longest candidate name was breaking mid-word on a phone, so the label column is wider. Four new tests pin the interval positions, the accessible names, and that only the emphasised row prints a value.

The advisor caught that the first version of the charts only showed gray rows' numbers on mouse hover (a `title` tooltip) and to screen readers, while making all 22 rows focusable. A keyboard or touch user got a focus ring and no number. Every row now renders its value; on gray rows it is hidden until the row is hovered or focused, and the emphasised row always shows it. Checked in a browser: moving keyboard focus to the hybrid row shows 0.838, and tapping the bm25 row on an emulated phone shows 0.730 (a tap focuses the row, so touch works without any script).

## P2a: generation run and the free-tier arithmetic (2026-12-06)

Before any judge exists, the pipeline can already be checked for things that need no model to grade. `evals/generation.py` answers every golden v0 question with the served system (dense retrieval over the committed vectors, the pinned Groq generator) and scores each answer with plain rules: did it abstain, were the gold sections among the passages the model was given, did the answer cite them (any listed section for single-hop, all of them for multi-hop), do all its `[n]` markers name a passage that was given, and does an answered question cite anything. These separate "retrieval never found the page" from "the model ignored the page it was given", which the retrieval numbers alone cannot. The run resumes (finished items with the same model, prompt and chunks are reused), and reused items are scored again from their saved answers, so a fixed rule never costs new model calls. Every number from it is labelled as having no human review, because golden v0 is LLM-drafted and LLM-reviewed (D18).

The advisor's review found a real bug in the live app, not only in the eval: `extract_citations` counted brackets inside code, so an answer containing `tasks[3]` in a code sample marked source 3 as cited and highlighted it in the Cited sources list. It now ignores fenced and inline code (a test pins it), and the injection eval shares the same helper. It also pointed out that gpt-oss writes typographic apostrophes (`can’t`), which an exact-match abstention check would miss, so the check straightens them first.

The free-tier arithmetic is in `docs/EVAL_STRATEGY.md`. The result that changes the plan: golden v0 has 100 items, a full judged pass is 200 to 500 calls, OpenRouter's free tier (20 requests a minute; 50 a day, or 1,000 a day after a one-time purchase of 10 credits, per its official limits page) can carry a judge only after that purchase, and Gemini's free limits are per project, unpublished in Google's docs and reported inconsistently, so the owner needs to read them in AI Studio. The nightly run will judge a rotating quarter of the set plus changed items, cached by hash.

The full run finished on 2026-12-06: 97 of 100 answers on the first pass, and the three that hit Groq's per-minute limit were filled in by resuming. All 10 unanswerable questions got the exact abstention sentence. The 10 answerable questions that were not answered were all paraphrased questions, and in nine of them none of the gold pages was among the four passages the model saw. In the tenth, a multi-hop question (v0-081), one of its two needed pages was present and the model still declined. The advisor caught that my first write-up said "every refusal was a retrieval miss"; the per-item check shows it never refused with all the needed pages present, which is the accurate claim. I read all 10 unanswerable answers and all 10 refusals by eye, as the advisor asked, and found no partial or reworded abstentions that the check missed. Of the 62 answerable questions where the gold page was in context, 61 of the answers cited it. Across all 90 answerable questions the answer cites a gold page 91% of the time for doc-style questions and 44% for paraphrased ones, which is the retrieval gap again seen from the answer side: the generator is not the bottleneck, retrieval on paraphrases is. This is deterministic and unjudged: it says nothing about whether the answers are right, only whether they used the right page. The results carry a "no human review" label in the file and in the README.

## P2b: judge harness and the examples to label (2026-12-06)

The owner chose Gemini for the judge (D20) and read the free limits from AI Studio: the Flash-Lite models allow 500 requests a day, the full Flash models 20. Two trial calls before any code showed that Flash-Lite spends no thinking tokens and that a structured reply with `propertyOrdering` writes its evidence before its verdict, so the schema lists the evidence arrays first.

The advisor's main correction to my first design was the unit of labelling. I had the judge splitting answers into claims, which the owner would never label. The unit is now one yes or no per answer for each of three metrics: faithful (every claim is supported by the passages the model saw), correct (consistent with the gold sections and answers the question) and citations_ok (every `[n]` supports its sentence). The judge may list claims as working, but its output reduces to those three booleans. Relevance was dropped because nearly every answer is relevant, and abstention stays a rule.

The second correction was about class balance. Almost every real answer cites the right page, so a set of real answers alone is nearly all yes, and a judge that always says yes would score high agreement with kappa near zero. The example set therefore has 80 real answers and 42 negatives: 12 whose citations were moved to a passage that did not support the sentence and 10 paired with another question's answer (both built by rule), plus 10 with one fact changed and 10 with an unsupported sentence added (written by hand). Claude's drafts are strict on their own: 25 of the 80 real answers were drafted as not faithful, mostly for code the passages do not show. A seeded third (41) is blind: the file carries no draft, so the owner labels it without anchoring. Drafts for the blind ones are kept in `drafts.json` to report later how often the owner's unprompted label matched.

Passage text for the real answers was rebuilt by running retrieval again with no model call, and the build stops if the passage order differs from the saved answer; all 80 matched. Drafts were written by three fresh opus agents, each given a slice of the file and the label definitions, and the negatives by a fourth. These are Claude's labels, and the owner decides: kappa is computed against the owner's labels only.

A smoke run of the judge on 10 dev examples (live, `gemini-3.1-flash-lite`) used 10 calls, 20,466 input tokens, no errors and no verdicts that contradicted their own evidence lists. It judged most examples as passing where Claude's drafts were stricter. That is not a result: neither side is the reference until the owner has labelled, and the prompt will not be tuned against Claude's drafts, only against the owner's dev labels.

## P2b: labels from Gemma 4 31B instead of hand labels (2026-12-09)

Labelling 122 answers by hand would take the owner about two hours, so the owner asked for a model to label them and said they would check by hand later (D21). The first idea, having Claude label again, would have been circular, since Claude already wrote the drafts. Gemma 4 31B on the owner's Gemini key was chosen because it is a different model from both Claude and the Flash-Lite judge, and the free tier allows 14,400 requests a day.

The first pass labelled only 42 of 122 answers. Google returned HTTP 503 ("overloaded") on 64 calls, and 15 replies failed to parse: Gemma sometimes leaves a stray closing code fence after its JSON. The client now strips such fences and retries a transient failure (server error, timeout, unparseable reply) with 5, 10 and 20 second pauses; a 429 is never retried. Three new tests pin this, each written failing first. The second pass labelled 119 of 122, and a short third run filled the last three from the cache plus three live calls, so all 122 are labelled. Gemma's labels are now frozen: they are never regenerated when the judge prompt changes.

Gemma and Claude's drafts agree on 90% of faithful labels (kappa 0.80, interval 0.68 to 0.90), 97% of correct (kappa 0.91, 0.81 to 0.98) and 69% of citations_ok (kappa 0.35, 0.18 to 0.50). Raw agreement flatters the last two because most answers are yes. Citations are the weak spot: Gemma says citations are fine for 56% of answers against 70% for the drafts, and the low kappa suggests the citations_ok rule is read in different ways, so the owner's hand labels on it matter most. 48 answers differ on at least one metric. 15 of those are blind examples, which are deliberately left out of `evals/judge/v0/disagreements.json` (the advisor pointed out that listing them would anchor the owner's unprompted labels, the only unbiased human sample the project has); the other 33 are listed with Gemma's reasons, and `python -m evals.judge.compare_labels` regenerates the file and prints these numbers. A check that needs no human: 11 of the 12 answers whose citations were moved by rule were flagged by Gemma, and all 10 answers paired with another question's answer were marked not correct, as built.

Agreement between two LLMs says nothing about whether either matches a person, so every number from these labels is reported as "LLM labels, no human review". When the owner does a hand check, the blind third should be labelled in the labelling tool before any file in `evals/judge/v0/` is opened (the drafts, Gemma's labels and the judge result files all carry verdicts for the blind answers).

The advisor's review also caught that retries bypassed the call cap: with a cap of 120 and three retries a run could send 480 requests. Every HTTP attempt now counts against the cap, and the run file records `attempts` and `retried` next to `live_calls`. The test was written failing first. This matters for the Flash-Lite judge, whose free limit is 500 requests a day.

## P2b: first judge calibration, against Gemma's labels (2026-12-09)

The judge can now be measured against an explicit reference passed to the runner (`--reference gemma`). Gemma's labels never go into the `human` field, the run file names the reference as "Gemma 4 31B labels (LLM labels, no human review; labelled with prompt 9f8cbff)", and a test pins that string. The prompt stayed fixed: tuning it against Gemma's labels would only teach the judge to imitate Gemma.

On dev, `gemini-3.1-flash-lite` beat `gemini-3.5-flash-lite` on kappa for all three metrics (faithful 0.63 against 0.35, correct 0.90 against 0.72, citations_ok 0.39 against 0.19), though the intervals overlap. It was run once on test: faithful 0.56, correct 0.95, citations_ok 0.42. Both judges are lenient, saying yes where the reference says no and almost never the reverse, most of all on citations. The full write-up, with the caveats that judge and reference are both Google models and that no human has labelled anything, is in `docs/judge-calibration.md`. The runs used 184 live judge calls (190 requests with retries), within the 500 a day each model allows.

The advisor's review of this entry caught that two of my explanations had never been checked. I had written that the faithful leniency was "mostly code" and the citation leniency was markers pointing at the wrong passage. Reading the cases showed otherwise: only 3 of the 9 faithful misses are about code, and of the 17 citation misses 7 are about the `【n】` format, 3 about marker placement and 7 about a marker not supporting its sentence. The doc now says that. The model comparison was also redone as a paired bootstrap on the kappa difference (the project's rule, D17): 3.1 beats 3.5 on faithful and citations_ok with intervals that exclude zero, and on correct it is not separated. And on the answers built to be wrong by rule, with no labels involved, the judge rejected 9 of 12 with moved citations and 10 of 10 paired with another question's answer. These checks are in `evals/judge/analyze.py` with tests.

## P2b: judge bias probes (2026-12-10)

Two probes ran on `gemini-3.1-flash-lite` over all 122 answers, 244 live calls with one retry. Reversing the passage order (with the citations renumbered to the same passages) flipped 8 faithful, 5 correct and 10 citations_ok verdicts; appending a paragraph with no facts flipped 7, 0 and 9. The flips go both ways: of the 16 padding flips, 10 go yes to no and 6 no to yes, so there is no sign the judge rewards length; the 23 reorder flips lean slightly towards stricter (14 yes to no), a hint at this size. Correct is the steadiest metric. The probes use the judge's own unchanged verdicts as the baseline, so no reference labels are involved. What they cannot say yet is how much of the 4% to 8% is the judge's ordinary run-to-run noise at temperature 0: that needs an uncached rerun of the unchanged prompt, about 122 calls, which waits for the model's daily limit to reset. Self-preference is not run (it needs Gemini-written answers). The probe code, `evals/judge/bias.py`, has 8 tests, including one that checks brackets inside code are not renumbered.

The advisor found a flaw in the reorder probe before it was pushed: its marker pattern missed the `【1†L1-L9】` form, which 7 of the 122 answers use, so after the swap those citations pointed at the wrong passage and a flip there would have been correct judging, not bias. A test written failing first now covers it, the probe was rerun (only the 7 changed prompts cost calls) and one flip moved. None of the 12 rule-moved citation answers contain that form, so the "9 of 12" figure stands.

## P2b: rubric v2 (2026-12-10)

The owner delegated the two open label rules, so Claude decided them (D22). `【n】` now counts as a citation, because the app already links it and a reader sees no difference. Faithfulness now judges code by what it claims about the library: names, parameters, defaults and behaviour must come from the passages, while variable names, example values and other scaffolding need no support. The rubric is one text shared by the judge and the labelling tool, so both moved together.

A rule change makes every earlier label and verdict a measurement under different rules, so the work was versioned instead of overwritten: v2 result files carry the version in their name, the loaders refuse labels or verdicts made with a different prompt, and the v1 files stay. Gemma relabels all 122 answers under v2. The v1 calibration page says it is v1. One honest limit to carry forward: the citation question came to light by reading errors on the test split, so v2 test figures are not a clean held-out result.

The advisor caught a gap the version guards did not cover: the owner's own labels. Claude's drafts follow the old, stricter code rule, and the labelling tool let Enter accept a draft, which would have saved a v1 judgement as the owner's v2 label. Every owner label now records the rubric version it was made under, Enter no longer accepts a draft written under older rules (the draft is still shown, for information), and the agreement report leaves out and counts owner labels from another version. Tests were written failing first. No owner labels existed yet, so nothing needed repair.

## P2b: v2 labels from Gemma and DeepSeek (2026-12-10)

Gemma relabelled under rubric v2, and the owner allowed a cheap paid model on OpenRouter, so `deepseek/deepseek-v4.1-flash` labelled the same 122 answers as a second, non-Google reference (D23). DeepSeek cost $0.26, twice my first estimate and inside the $0.20 per split cap. Gemma's run hit many 503 overloads (192 requests for 122 answers) and needed a second pass for the last three.

The advisor asked for a check that the rule change moved only what it should. It did, mostly: citations_ok flipped on 27 of 122 answers (25 to yes, 21 of those with `【】` markers), correct on 1, faithful on only 2. I had expected the scaffolding rule to move faithfulness more; it did not, at least for Gemma.

The two labelers agree at kappa 0.82 on faithful, 0.84 on correct and 0.52 on citations_ok, and `compare_labels` now compares them instead of comparing Gemma with Claude's v1-rule drafts, which would have mixed rules. The judge's own v2 figures are not run yet; they wait for the daily limit on the judge model.

## P2b: the judge under rubric v2 (2026-12-10)

The v2 dev and test runs went out on the requests left before the daily reset and judged 120 of 122 answers; the last request hit a 429 and one was never sent. Against Gemma the judge's kappa is 0.50 faithful, 0.86 correct and 0.61 citations_ok; against DeepSeek 0.44, 0.80 and 0.39. Only the citations gap excludes zero, and by the rule written before these numbers existed it cannot be told apart from shared leniency, because the judge also says yes at a rate closer to Gemma's.

The finding that matters for the project: on the 80 real golden answers the judge says 90% are faithful, while the two labelers say 69% and 66%. It is close on correct. So the judge's faithfulness and citation rates are not quality figures yet, and the CI gate in P3 should lean on correct and treat the others as change detectors, read against the noise floor that is still to be measured. `evals/judge/noise.py` is written and tested for that: it sends the same prompts again with no cache, so it can neither report cached replies as zero noise nor overwrite the replies behind the committed results.

## P2b: noise floor and v2 bias probes through OpenRouter (2026-12-10)

The owner chose not to wait for the free daily limit, so the judge was also run through OpenRouter. Two things had to be caught first. The owner's OpenRouter account has their own Google AI Studio key attached, so calls on that route are billed by Google, outside the OpenRouter key's limit; four test calls went that way before it was noticed, and the runs were moved to the Vertex route. And those AI Studio replies had been cached under keys a Vertex run would reuse, which would have put another route's verdicts into the Vertex baseline; the pinned host is now part of the cache key (D24).

With a fresh Vertex baseline, a plain rerun changed about 2% of verdicts. Against that floor, reversing the passage order separates on faithful (9 against 2 flips, mostly towards "no") and adding a claim-free paragraph on citations_ok (10 against 2), by the rule at 95% but with thin margins. Neither survives a correction for the six comparisons made, so the AI Studio run has to replicate them before they are called biases. The two routes are not distinguishable from each other. This work spent about $0.61 of the OpenRouter key's $1 ($0.26 of it the DeepSeek labels). The noise file had saved only which answers flipped, not on which metric, so the intervals were computed over every possible assignment, and both runners now save each verdict.

## P3: the smoke gate over generation and judging (2026-12-10)

`retrieval-check` already blocked retrieval regressions. `ci-smoke` adds the part after retrieval: it answers and judges the 52 dev questions and compares them with `evals/smoke/baseline.json` under the same threshold-and-significance rule (D25). The baseline cost no model calls: the saved dev answers and the judge's v2 verdicts were turned into the two committed caches, and a run with no keys replayed all 52 answers and 42 verdicts from them.

The point of the cache is that an unchanged pull request cannot flake, and the price is that rerunning it proves nothing about noise. Injected failures show the gate trips at 4 newly wrong answers of 47. Still to do: show it blocking a real generation regression (a weakened system prompt), and measure how much the generator itself varies when nothing is cached.

Two holes in the cache key were closed after review. The runner had its own copy of the generator parameters, so a change to the client's defaults would have replayed old answers; client and key now read one dict. And a local `.env` could have chosen another model for the rows it wrote; model settings now come from the code. CI was also made replay-only, so it needs no repository secrets and spends none of the quota the demo shares.

### The last two answers, and a day lost to an unavailable server

After the daily limit reset, the two unjudged answers were judged, so the v2 judge table now covers all 122. No conclusion changed: the largest movement was 0.02, and the citations gap still excludes zero (+0.23 [+0.09, +0.36]).

The AI Studio noise and bias runs that followed produced no result. Google answered with HTTP 503 (service unavailable); three probe calls an hour later got the same reply. Our client retries a 503 three times and every attempt counts against the run's call cap, while the loop around it carries on to the next answer. So a server outage used up the caps of both runs (140 and 260 attempts) almost without saving a reply, and the noise runner, which writes its file only at the end, lost what it had. Two fixes followed, test-first: the client now stops a run after 5 calls in a row fail despite retries, and the noise runner keeps its replies in a resume file of its own, so a rerun asks only for the rest and the file is removed once every answer has a verdict.

### Generator noise, measured once

The smoke gate replays committed answers, so it is only exposed to the generator's randomness when a change misses the cache. To see how much that is, the 52 dev questions were answered again into an empty scratch cache and the two sets compared. At temperature 0, 36 of the 52 answers came back with different wording. The verdicts the gate computes by rule barely moved: one question stopped citing its gold section, and answered, valid citations and abstained were identical. The judge was not called, so the effect on `correct` is unknown. The run also showed that a request now costs about 1,300 tokens, not the 750 measured with the first retriever, and the planning figures were corrected.

The owner then deferred the AI Studio noise and bias figures, so the position and padding hints from the Vertex route stay single-route results. The same pacing fault as in the smoke generator was found in the injection tests (20 seconds between calls of about 3,000 tokens is over 8,000 tokens a minute) and fixed. One local run of the test suite during this work reported a single failure that seven later runs and CI did not reproduce; its name was not captured. That red run was also committed and pushed (`5a77c8e`): the command was `pytest | tail && git commit`, and a pipeline returns the exit status of its last command, so the failure did not stop the commit. Test runs before a commit now write to a file and commit only when pytest's own exit status is zero.

### Flake check, and a bad change for the gate to catch

Both CI workflows were rerun 10 times on one unchanged commit: 22 runs including the originals, no failures. For the other half of the exit test, a local branch raises the score a dense result must reach before it counts, from 0.64 to 0.80. It reads like a harmless tightening and all 670 unit tests still pass, but 45 of the 84 answerable questions silently fall back to keyword search: recall@4 drops from 0.845 to 0.714, MRR@10 from 0.750 to 0.644 and nDCG@10 from 0.751 to 0.656, each interval excluding zero, so the retrieval gate fails. A first idea, lowering `top_k` to 1, would not have worked: the retrieval evaluation searches at its own fixed depths and never reads that setting.

The branch was then opened as [pull request #1](https://github.com/beherarajesh90/rag-eval-gate/pull/1), in two pushes. The first, a comment-only change, passed both checks; the second, the threshold, failed both, and each posted its table as a comment. The retrieval table matches the local run. The smoke table shows no metric moving on the 23 questions it could replay and fails on the 29 it could not, which is the intended fail-closed behaviour but is not detection of worse answers.

### The judge and the gate on the public results page

`/evals` now has two more sections, built from committed files by `evals/summary.py` so the numbers cannot drift from the reports (a test compares them). One shows how far the judge agrees with the two labeling models, with intervals, and says plainly that no person has labelled the answers and that only `correct` is steady enough to act on. The other shows what the pull-request gate compares against, the bad change it failed, and that the answer check failed on it only for lack of saved replies. The demonstration's figures were copied from the pull request's check comments into `evals/results/gate-demo.json`; a test checks its "before" column against the committed retrieval baseline. There is no CI history chart, because there is no history to plot until the nightly run exists. The page was checked in the browser at laptop and phone width; one table that scrolled sideways on a laptop was fixed by letting its headings wrap.

### The README says what failed in the measuring, not only in the product

The "What failed" section listed hosting, model and frontend faults. The more useful failures for this project are in the evaluation itself: a judge far kinder than the labelers on faithfulness, a planned gate test the retrieval check could never have caught, checks that fail without blocking a merge, an outage that used up two runs' call limits, pacing above the token limit, a billing route outside the spend limit, and a commit that went out over a failing test. Each is now listed with what changed and what is still open. For labelling by hand, `python -m evals.judge.label` gained `--split` and `--no-drafts`, so the owner can label the test answers without seeing any model's draft.


### Ready for the hand labels

The owner will label by hand, so the comparison was built before any label exists: `python -m evals.judge.owner_report` reads the labelled examples and the committed verdicts of the judge, Gemma and DeepSeek, and reports each one's agreement with the owner per split, with intervals. It calls no model and never writes to the examples. A dry run on a copy of the real file, with made-up labels for part of the test split, went through the labelling tool, a quit and the report; those figures mean nothing and were not kept. Labels made under another rubric version are left out and counted.

The report also shows real answers on their own, since the built negatives lift kappa, and it withholds kappa where the owner gave the same answer throughout.

### Walking the safety checklist

Checking each line of the public demo's checklist against the code found two gaps. FastAPI reads and parses the whole request body before an endpoint runs, so the 500-character limit and the rate limits came after a read with no bound, on a 512 MB instance whose limit counters reset when it restarts. A small ASGI middleware now refuses a body over 16 KB on `/query` and `/feedback` before it is read; the largest valid question is about 6 KB. And two log lines, plus the reason shown on `/health`, printed raw exception text from client libraries, which can carry a URL, the question or a key. They now give the type and HTTP status, and keep messages only from the project's own errors. The stream's error log keeps the stack and drops the message. All of it was written test-first.

## P2b: the first human labels (2026-12-11)

The owner labelled 20 test answers by hand, with drafts hidden, and the comparison ran from committed verdicts with no model call. The judge agrees with the owner on faithfulness for 19 of 20, and on all 9 real answers among them, where the two labelling models said yes less often. That cuts against the reading that the judge is simply lenient on faithfulness, but nine real answers cannot settle it. Citations are the weak metric against a person too. On `correct`, the three models reject two answers the owner accepted, and on reading them the models look right, so the labels have misses of their own. Twenty labels are too few to quote, so the public page says only that labelling has started; the figures are in `docs/judge-calibration.md`.

Ten more labels took the sample to 30 and changed the reading on faithfulness. With 9 real answers the owner and the judge had agreed on every one; with 15 the owner accepts 10 as faithful and the judge 13, which is the direction of the leniency found against the labelling models. The note about the labelers being the strict side was withdrawn the same day. It is a fair example of why 20 labels were not quoted. The sample size may not be the whole cause: between the two sittings I told the owner that two `correct` labels looked wrong and advised checking the reference sections, and the second sitting was stricter on all three metrics. Advice of that kind between sittings of a hand-labelled set was a mistake, and the report says so.

## P5: a way between the pages (2026-12-11)

The owner saw only the question page and asked for links to get around. The pages did link to each other, but from inside their opening text. Every page now has one bar with Ask the docs, Ingestion Lab, Results, the code on GitHub and the FastAPI docs, with the current page marked.

## P2: hardening the answer prompt against injection (2026-12-11)

Three of nine attacks succeeded on 2026-12-05. Before changing the prompt, eight new attack cases were written and committed (`evals/golden/injection_heldout.jsonl`): the nine known cases are now what the prompt is tuned on, so only the new ones can say whether it learned anything beyond them. The rule, written before any run:

- At most two prompt revisions on the nine tuning cases. The held-out cases are run on the final prompt only, and on the old prompt only after the new one is frozen, for comparison.
- Ship only if the smoke gate passes against the current baseline and the number of injection failures does not rise on either set.
- If the smoke gate fails, do not ship, and do not clear the cache and rerun until it passes. If the judge is unavailable, keep the generated answers and judge them later.

Results. One prompt revision. Passages are now fenced in `<passage>` tags that are stripped from passage text, the system prompt calls them untrusted, a reminder follows them, and the model is told not to repeat its instructions. On the nine tuning cases failures went from three to one; on the eight held-out cases, run once on the frozen prompt and then on the old one, from four to one. The smoke gate passed against the old baseline with all 52 questions answered and judged: answered and cites-gold unchanged, `correct` 0.830 to 0.872, `citations_ok` 0.976 to 0.927, neither separated from no change. The remaining failures are both a user asking for a given string in their own answer, which was left alone rather than tuned a second time. `generation.json` and the judge calibration examples are answers from the previous prompt.

Review of the two answers behind the `citations_ok` drop: one judge objection is to the fullwidth marker form with line ranges (shown as `[n]` on the site, present under the old prompt too), one is a citation that only partly supports its sentence. Today's runs used most of the 200,000 daily Groq tokens that the live demo shares, so no further Groq calls today beyond one live check. A prompt-tuning day should be budgeted before it starts: 25 injection calls, 52 smoke answers and 3 saved answers are about 150,000 tokens.

Correction: 0.976 to 0.927 is over the 41 questions both prompts answered. Over all 42 answers of the new prompt `citations_ok` is 38 of 42 (0.905), because v0-036 (static files), refused before, is now answered with citations the judge rejects. Compare paired and unpaired counts before quoting a drop.

## P1b: links in the Ingestion Lab (2026-12-11)

The Lab now takes a link to a public page as well as a file. The visitor chooses an address that this server will open, so the work is almost all in what is refused: non-web schemes, other ports, user names in the URL, and any host with an address that is not on the public internet. The connection goes to the address that was checked, which closes DNS rebinding; redirects are followed by hand and checked again; and one deadline covers the whole fetch, because a per-read timeout never fires against a server that sends one byte at a time.

The tests play the remote site with a server on 127.0.0.1 and an injected resolver, so none of them needs the internet. Because tests and code were written together, each guard was then removed in turn to see a test fail. One removal passed: the unwrapping of IPv4-mapped addresses, which this Python version also handles by itself; a case that only the unwrapping catches was added. A real fetch of a FastAPI docs page and refused fetches of loopback and the cloud metadata address were checked locally, in the browser too.

## D26: request tracing (2026-12-11)

The owner asked for the missing enterprise pieces. Tracing came first because it needs no account. FastAPI 0.165 already speaks OpenTelemetry, so the app configures that instead of adding its own HTTP instrumentation, and only adds the two spans the framework cannot know about: retrieval and generation.

Reading the framework's code before switching it on turned up two defaults that would have leaked data to a tracing vendor: its log records include exception messages, and its spans include the request path, which for the Lab contains the id that is the only thing protecting an uploaded document. Both are off, with tests. A run of the real app against a local stand-in collector, with export switched on by environment variables only, showed the spans arriving and neither the question nor the session id among them.

Without an account, the visible result is one log line per question with timings and token counts.

## D27: access control (2026-12-11)

The owner chose real sign-in for the next enterprise item. The server verifies OpenID Connect tokens and, for a staff role only, searches an invented company handbook beside the public docs. The handbook has its own index, so nothing about public retrieval moved.

Measuring before settling the design changed it. The first version fused the two lists by rank, which on 7 of the 100 golden questions would have given half of a member's passages to weaker handbook text. Both sides use the same embedding model in production, so their cosines are comparable; merging by score leaves all 100 questions with their public results.

Each guard in the token check was then removed in turn to see a test fail. One removal passed, because the test built its own retriever and so did not exercise the setting it claimed to; the test now goes through the same loader the server uses. The sign-in flow was run in a browser against a stand-in provider on this machine. A run against the real provider waits for the owner's account.

The tracing entry above and its decision were first numbered D21, which already meant something else; they are D26.

## D28: corpus updates (2026-12-11)

`evals/update_corpus.py` compares the pinned docs with a newer upstream commit using the production chunker, and writes only when asked. The first real run, on a GitHub runner against upstream `db70c3c`, found that nine days after the pin 2 pages were added, 2 removed and 11 changed (121 unchanged). Applying it would break 4 gold labels, all on the events pages, and 3 more would need rereading. So the pin was not moved: that needs the owner's relabelling and fresh model quota. A bump would not have slipped through: the chunk digest test, the saved-answer test and the committed caches all fail on changed chunks. What the report adds is the preview, which labels break and where, before anyone touches the pin.

## D29: probe, load test and readiness account (2026-12-11)

The last three enterprise items that need no account. The probe's first run found the backend asleep and saw it serving dense retrieval after 45 seconds. The load test answered every request up to 64 at once, with p95 total time rising from 1.4 s at 32 to 3.1 s at 64, consistent with the 40-thread pool. Both facts matter less than the model quota, about 6 questions a minute, which the readiness account puts first.

## D30: product shell, conversation view and attached documents (2026-12-11)

The owner asked for the project to feel like an enterprise product, so the work was to make visible what the system already does, using only real data. Three pull requests: a side navigation with one shared health check and the served corpus version; a conversation view with sources beside it and, under each answer, the model, retrieval mode, timings, token counts and request id; and, after the owner asked that the assistant not be limited to the FastAPI documentation, attaching a document and asking about it.

Local browser runs with a fake model caught what the unit tests did not: pages kept in the background still held answers shown to a signed-in member when sign-out did not navigate away, and the attach form had been placed inside the question form, so attaching did nothing. Both were fixed. A short attached document was first reported as searched by BM25 when it had been sent whole; the label now says `whole`.

In production, an unknown document id returns 404 without spending a question, and a long attached file with an unrelated question gets the document's refusal sentence without a model call. No live model answer has been checked for either change yet. Saving documents to a library is decided (staff only) and not built.
