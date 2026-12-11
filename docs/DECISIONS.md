# Decision log and open questions

## Decisions

### D1. Corpus: FastAPI + Pydantic + Starlette docs (amended by D16: benchmark is FastAPI only)
Open license, markdown, cross-references between the three projects give natural multi-hop questions, and the owner can judge answers. Cost: heavily memorized by LLMs, so contamination mitigations are mandatory (closed-book row, version-pinned questions).
Alternatives considered: PostgreSQL docs (large, exact-term heavy), Kubernetes docs (large, many near-duplicates), arXiv papers (PDF parsing cost), own documents (no outside ground truth).

### D2. Plain Python pipeline
Own pipeline with `sentence-transformers`, `bm25s`, FAISS, direct LLM SDK calls. Shows understanding of internals and keeps the Docker image small.
Alternatives considered: LlamaIndex (faster start, more abstraction to explain), LangChain/LangGraph (most recognized keyword, heaviest footprint). An agentic extension with LangGraph stays possible later.

### D3. Backend on Hugging Face Spaces (superseded by D13)
Free CPU with enough RAM for embedding model and reranker. Alternatives: Render free (too little RAM), Cloud Run (needs a card).

### D4. Index baked into the image
No external database for a corpus this small. Removes a failure point and a cold-start dependency. Revisit only if the corpus grows past about 100 MB.

### D5. Gold labels at section level
Keeps chunking ablations comparable.

### D6. Judge is a different provider from the generator
Avoids self-preference bias; quantified in bias tests.

### D7. CI gate uses threshold AND paired-bootstrap significance
Avoids flakes from LLM noise and small samples. Nightly full run is the real gate for mid-size drops.

### D8. Golden set: synthetic draft plus human verification
Credible labels at realistic effort. Fully synthetic would make calibration circular.

### D9. Public standalone monorepo
Unlimited free Actions minutes and portfolio visibility.

### D10. LLM providers
Groq (generator), Gemini (judge), OpenRouter free models (fallback), small paid budget for offline reference runs only. Free providers only on the public demo.

### D13. Backend runs on Render, not Hugging Face Spaces
Decided 2026-12-02 by the owner. Creating the Docker Space failed with HTTP 402: Hugging Face now requires a PRO subscription for Gradio and Docker Spaces on free CPU Basic. Options were Render's free Docker web service, a Vercel Python function, or paying for HF PRO ($9/month). Render keeps the same Dockerfile (only the port now comes from `PORT`) and a single instance, so the in-memory per-IP limits stay meaningful.
Trade-off accepted: about 1 minute to wake after 15 minutes idle, compared with 1 to 3 seconds on Vercel. The frontend already shows a waking message while it polls `/health`. `rag/space_bundle.py` is kept for a possible HF deployment but is no longer on the deploy path.
Carried risk for P1: Render's free instance has 512 MB RAM, likely too little for the dense model plus the cross-encoder reranker. Benchmark memory at the start of P1 and revisit the host if needed.

### D14. Ingestion Lab: any document, with visible loading, chunking and retrieval
Decided 2026-12-02. The owner wants to demonstrate loading and chunking, and to let recruiters and the public try the system on their own material (PDF, web page, later images). Claude chose the product shape at the owner's request: a public Ingestion Lab that shows each pipeline stage (load, chunk, retrieve) on an uploaded document or URL with no LLM calls, and later an audit that compares chunking strategies by retrieval hit rate on auto-generated questions. Design: `docs/superpowers/specs/2026-12-02-ingestion-lab-design.md`.
Alternatives rejected: plain "upload and chat" (common, weak signal, quota cost per question) and a persistent personal knowledge base (needs an external database, still "chat with my docs").
Unchanged: the FastAPI, Pydantic and Starlette docs stay the fixed, human-labeled benchmark for the golden set, judge calibration and CI gate. Lab sessions are in memory and temporary, so D4 (index baked into the image) still holds for the benchmark.
Trade-offs accepted: more scope (two new phases, P1b and P3b); new attack surface (uploads, URL fetching), handled with limits, SSRF checks and Turnstile on lab endpoints; audit numbers on visitor documents come from synthetic questions and are labeled unverified.

### D15. The live demo does not rerank; reranking is measured offline
Decided 2026-12-02 by Claude after the P1 benchmark (`docs/DEPLOYMENT.md`): no cross-encoder fits Render free at usable latency (MiniLM-L6 about 5 s per query on one local thread, about a minute at 0.1 CPU; `bge-reranker-base` exceeds 512 MB). The live pipeline is BM25 plus dense (fastembed bge-small, ONNX) fused with RRF. The ablation still measures the reranker offline and reports its gain and its cost, and `/evals` marks which row is the deployed configuration.
Alternative deferred: a hosted rerank API. It adds a third party to every chat request, per-query latency and a request cap, and its free tiers were not verifiable from official pages. Revisit if the ablation shows a large reranking gain.
This deviates from the base spec's goal of a cross-encoder in the live pipeline.

### D16. Benchmark corpus is FastAPI only; P1 builds generic loaders instead
Decided 2026-12-03 by the owner, amending D1. The fixed, human-labeled benchmark stays on the FastAPI docs (pinned commit, 1,193 chunks). Pydantic and Starlette are not ingested. The effort goes into the generic pipeline instead: one `Document` model with loaders per format (markdown, PDF, HTML now; images later), which the Ingestion Lab (D14) uses for any upload.
Trade-offs accepted: no cross-project questions and no project filter demo. Multi-hop questions still come from FastAPI pages that must be combined. Less labeling time. The Pydantic and Starlette inspection notes stay below in case the corpus is widened later.

### D17. Qdrant as the vector store; embedding models chosen by a bake-off
Decided 2026-12-03 by the owner. The project uses Qdrant (in-process for tests and CI, a Qdrant server for serving later) instead of committed numpy vectors, so it shows a production vector store with native hybrid search, filters and upserts. Pinecone was considered (no in-process mode, so CI would need a key) and pgvector (hand-written hybrid SQL). Dense, sparse and reranking models are picked by a staged bake-off on the golden set with a paired bootstrap; candidates include local CPU models, Ollama GPU models on the laptop, a free OpenRouter model, and OpenAI as an offline-only reference. The public demo still never uses a paid key, and uploads are embedded only by local models. Hosting (locked 2026-12-03): Render free for the backend, which embeds questions with the winning CPU model, plus a Qdrant Cloud free cluster kept awake by a daily ping; $0. The live service is unchanged until P1e ships. Design: `docs/superpowers/specs/2026-12-03-vector-store-and-embeddings-design.md`.

### D11. Code lives in a nested repo inside a private parent folder
Decided 2026-12-02. The code lives in its own repo with its own public GitHub remote, nested inside a private folder that is itself a separate git repository with unrelated content. That parent repo must never be made public. Required at setup: add this repo's path to the parent `.gitignore` so the parent does not track or accidentally commit the nested repo. These planning docs stay in the parent folder as notes and are copied into the nested repo's `docs/`.
Trade-off accepted: everything is in one place, but nested repos are easy to confuse. Always check `git rev-parse --show-toplevel` before committing or pushing.

### D12. Labels are drafted by Claude, reviewed by the owner (with safeguards)
Decided 2026-12-02. The owner asked Claude to produce the labels (golden questions and judge examples) and will review them. This risks the anti-goal of circular calibration if the review is shallow, so the protocol in `docs/EVAL_STRATEGY.md` applies:
- Every label records its origin: `llm_drafted`, `human_reviewed`, `human_corrected`, or `human_written`.
- The labeling model is a different model family from the judge under test.
- The owner reviews every item; corrections are recorded, and the correction rate is reported.
- A random blind subset (about 50 judge examples) is labeled by the owner without seeing the draft label. Human-versus-draft agreement on this subset is reported, and kappa for the judge is computed against the human-reviewed labels, with the blind subset reported separately.
- The write-up states plainly how labels were produced. Hiding this would damage credibility; stating it with the correction rate and blind-subset agreement is a strength.
- Hard cases (about 30) are written or rewritten by the owner, not drafted by an LLM.

### D18. Golden v0 retrieval labels are reviewed by a model, not the owner
Decided 2026-12-03 by the owner, amending D12 for golden v0 retrieval labels only. Claude drafts the items in session; a fresh-context Claude opus agent reviews every item against the gold sections and pooled BM25 plus dense candidates; items record `label_origin` `llm_reviewed` or `llm_corrected` and `reviewed_by`. Cost accepted: drafter and reviewer share a model family, so shared blind spots survive, and the results are labelled "no human review" wherever they are published. D12 still governs the P2 judge labels. A human spot check of a random subset can be added later through `evals/review.py` to report human agreement.


### D19. The Ingestion Lab ships before Turnstile and a parse-time limit
Decided 2026-12-05 by the owner ("just a project which I can showcase... let's handle those later"), amending D14, which put Turnstile on the Lab's upload endpoint from P1b. The Lab's load, chunk and retrieve steps go live now with file uploads only. In place: limits on upload size (5 MB, checked from Content-Length before the body is read), PDF pages (50, counted before text extraction), extracted text (300,000 characters), at most 20 documents in memory for 60 minutes each, and separate per-client limits for uploads and for chunk and search calls, so the Lab never touches the chat quota. Deferred, with the risk accepted by the owner: Turnstile, a time limit on parsing, a memory cap (the risk is the session cache, not one file: measured on Render, the service idles at about 336 MB of a 537 MB (512 MiB) limit, leaving about 200 MB, and each 300,000-character document with two cached chunkings adds about 9 MB, so about 20 such documents fill the instance, which is roughly the 20-document cap; in the worst case, four cached chunkings per document all at small sizes, fewer than 10 could, though that case is extrapolated, not measured; a restart would also interrupt the chat; the settings to lower are `MAX_SESSIONS` and `CHUNKINGS_PER_SESSION` in `backend/lab.py`), and dense retrieval in the Lab (BM25 only for now). Not deferred, by Claude's call: URL ingestion stays out until the SSRF checks in D14 exist, because an unchecked fetcher would let anyone make the server request internal addresses, which is a vulnerability of the server, not a trade-off of the showcase.

Follow-up 2026-12-11: the SSRF checks exist (`backend/url_fetch.py`), so URL ingestion is built, with a global daily cap and a limit on simultaneous fetches added because per-client limits can be dodged by changing address. Turnstile stays deferred, so anyone can make the server fetch a public page within those limits.

### D20. The judge runs on Gemini (free tier), with the key in `.env`
Decided 2026-12-06 by the owner ("I would like to use Gemini"), resolving the judge-provider choice in `docs/EVAL_STRATEGY.md`. The judge is a Gemini model, a different provider and family from the Groq gpt-oss generator (D6). The owner put `GEMINI_API_KEY` in `.env` (git-ignored); the key was checked with a read-only model-list call and never printed. The key and any Gemini calls stay offline: the public demo never calls Gemini. Limits read from the owner's AI Studio page on 2026-12-06 (table in `docs/EVAL_STRATEGY.md`): Flash-Lite models allow 15 requests a minute and 500 a day, the full Flash models only 20 a day. The judge is therefore a Flash-Lite model (candidates `gemini-3.1-flash-lite` and `gemini-3.5-flash-lite`; the final pin is chosen on dev by agreement with the human labels and recorded in every report), with a full Flash model used only for a small reference comparison. The judge runs through an injectable client so tests need no key.

### D21. Gemma 4 31B labels the judge examples for now; the owner checks by hand later
Decided 2026-12-09 by the owner. Labelling 122 answers by hand takes about two hours, so the owner chose a second model as labeler ("just gemma 4 31b is enough for now. I will evaluate it later by hand"). Gemma 4 31B (`gemma-4-31b-it`, free on the owner's Gemini key, 14,400 requests a day) labels every example with the judge's own prompt. It is a different model from both Claude (who wrote the drafts) and the Flash-Lite judge, though it is still made by Google, so some shared bias with the judge is possible. Its labels live in `evals/judge/v0/gemma-labels-*.json`, never in the `human` field, and every number computed from them must be reported as "agreement with LLM labels (Gemma 4 31B, no human review)". It can't be reported as human calibration or as a kappa against humans. The owner's hand labels, when they exist, stay the only reference for a human-calibrated claim, and the labelling tool still works unchanged. `evals/judge/v0/disagreements.json` lists the non-blind answers where Gemma and Claude's drafts differ, as the shortest list to check by hand first; the blind examples are left out on purpose, and the owner should label the blind third in the labelling tool before opening any file in `evals/judge/v0/` (the drafts, Gemma's labels, `disagreements.json` and the judge result files all carry verdicts for blind answers), so that sample stays unanchored. Gemma's labels are frozen within a rubric version: they are never regenerated to chase the judge's agreement, and only a change to the label rules by the owner (or delegated by them) starts a new version (D22). The Gemma labels are used to choose between judge models with the prompt held fixed; the judge prompt is not tuned against them, because any gain would only teach the judge to imitate Gemma under the same prompt, and judge-versus-Gemma agreement is inflated anyway since both are Google models given the same prompt. Cost if wrong: a judge tuned against Gemma's labels may inherit Gemma's biases, which the later hand check is meant to measure.

### D22. Rubric v2: `【n】` is a citation, and code is judged by what it claims about the library
Decided 2026-12-10. The owner delegated both open label rules ("pick the best for me"), so these are Claude's calls and the owner can reverse them.
- **Citation form.** `[1]`, `[1, 2]`, `【1】` and `【1†L3-L5】` all count, and `citations_ok` is about whether the marker's passage supports its sentence. The app already treats every one of these forms as a citation and links it, so a reader sees no difference; penalising the bracket shape measures the generator's typing habit. If format compliance ever matters, a regex in the generation eval should check it, not a model.
- **Code in faithfulness.** Library functions, classes, parameters, decorators and settings, with their arguments, defaults and return behaviour, must be stated in a passage or follow from one. Scaffolding that says nothing about the library (variable names, example values, creating the app object, imports of names the passages use, print statements) needs no support. The harm to a user is an invented API, not an invented variable name. Measured after the change: Gemma's faithful labels moved on only 2 of 122 answers, so for that labeler the stricter wording had not been what decided its labels.
- **Cost if wrong:** a snippet whose scaffolding is itself wrong (for example a broken import path for a name the passages use) passes as faithful. `correct` still catches it only if it contradicts the reference.
- **What changes:** this is rubric v2. The shared rubric and the judge prompt change together, so the owner's later hand labels follow the same rules. Gemma relabels under v2 into `gemma-labels-v2-*.json`; the v1 files and results stay as the record of v1. Result files carry the version in their name, and the loaders refuse labels or verdicts made with a different prompt. Claude's drafts were written under the stricter v1 code rule and are not rewritten; the labelling tool says so next to each draft.

### D23. A second, non-Google labeler through OpenRouter (paid, spend-capped)
Decided 2026-12-10: the owner allowed the OpenRouter key and then "a good cheap model" on it. The calibration's main weakness was that judge and reference are both Google models given the same prompt, so `deepseek/deepseek-v4.1-flash` ($0.12 in, $0.48 out per million tokens when chosen) labels all 122 examples under rubric v2 as a second reference (`labels-v2-deepseek-v4.1-flash-*.json`). It is neither Google, Anthropic nor the generator's family. Spend is limited in code (`--budget-usd`, which a paid model cannot be run without) on top of the key's own $1 limit; requests ask providers not to collect prompts. What is sent is public FastAPI documentation and the system's answers. It is a labeler, not the judge: the judge stays on the owner's free Gemini key, and the public demo still never uses a paid key. Its labels are LLM labels and are reported as such; with Gemma's they give three pairwise agreements, not a voted truth. `disagreements.json` now lists where these two labelers differ (non-blind answers only), replacing the earlier comparison with Claude's v1-rule drafts. Its providers vary between requests, which the run file records. A resumed run rewrites its file's counts with the last pass only, so a paid run is not resumed into the same file, or its recorded cost would be too low.

### D24. The noise and bias runs also go through OpenRouter, on Vertex, as a separate series
Decided 2026-12-10 by the owner ("use openrouter"), rather than waiting for the free daily limit of the judge model to reset. The same judge model (`google/gemini-3.1-flash-lite`) is called through OpenRouter pinned to Google Vertex, with its own baseline over all 122 answers, its own noise floor and bias probes, in files tagged `or-`. The native AI Studio series stays the calibration of record. A routed result is compared only with routed results until the rule in `docs/judge-calibration.md` shows the routes match.
- **Not AI Studio through OpenRouter:** the owner's OpenRouter account has their own Google AI Studio key attached, so those calls are billed by Google directly and the OpenRouter key's limit cannot see or stop them. Four test calls went that way (about $0.002) before this was noticed. The runs avoid that route; nothing in the account was changed. The budget guard now counts such upstream cost if it ever occurs.
- **Spend limits:** `--budget-usd` per run, inside the key's $1 limit.
- **Unchanged:** the public demo never uses a paid key. Paid judging in a nightly CI would be a recurring cost and is the owner's decision.

### D25. The pull-request smoke gate runs all dev questions from committed caches
Decided 2026-12-10 (delegated by the owner: take decisions on your own).
- **Scope:** all 52 dev questions of golden v0, not a sample of about 30. A cached reply costs nothing, and more questions give the paired bootstrap more power. The test split never runs here.
- **Gated** (drop over 0.05 and the 95% paired-bootstrap interval excludes 0): answered, gold in context, cites gold, valid citations, abstained, and the judge's `correct`. **Shown, not gated:** `faithful` and `citations_ok`, which the judge cannot carry. The thresholds are the retrieval gate's and were set before the baseline was built.
- **Caches:** generator and judge replies are committed in `evals/smoke/cache/`, keyed on everything sent (so a change to retrieval, `top_k` or a prompt is a miss). The older item-level reuse in `evals/generation.py` is not used: it ignores `top_k` and the passages.
- **CI replays only** (`--max-calls 0`) and holds no secrets. A cache miss fails the gate; the author refreshes locally with their own keys and commits the new rows. Rows made in CI would be thrown away and paid for again on every rerun, out of the Groq quota the public demo uses. The committed rows and baseline are reviewed like code: nothing stops a hand-edited row.
- **Fails closed:** an item that did not run or is missing fails; a different judge model, route or judge prompt is not compared.
- **Settings from code:** the generator parameters have one source (`rag.llm.generation_params`) and the runner ignores `GENERATOR_MODEL` and `TOP_K`, so a model change is a reviewed code change. If the deployed service overrides them, the gate does not see it.
- **What it can see:** about 4 of 47 answers newly wrong (8.5%), 3 of 5 for abstention, and the judge itself misses 8 to 19% of the answers a labeler calls wrong. Judge noise alone (2 of 122 verdicts per rerun) caused a false failure in 4 of 2,000 simulated runs. Generator noise on a cache miss, measured once (2026-12-10) by answering the 52 questions again with an empty cache: 36 answers changed wording and 1 verdict flipped, `cites_gold` on one question; answered, valid citations, abstained and gold-in-context did not move. A flip rate of 1 in 47, all in the bad direction, gives about a 2% chance of the 4 drops that fail the gate. One flip is too little to fix the rate: at 5% the chance would be about 21%. Whether `correct` moves on the changed answers is not measured.

## Open questions

1. ~~Repo location and name.~~ Resolved: D11. Repo folder name `rag-eval-gate`; confirm the GitHub repo name when creating the remote.
2. ~~Human labeling time.~~ Resolved: D12. Remaining need: the owner sets aside review time in P2 (about 150 questions, about 150 judge examples, plus about 50 blind labels). Build a fast review tool (CLI or sheet) so each item takes seconds.
3. **Which Groq and Gemini models** to pin. Verify current names and free-tier limits at the start of P0.
4. **Which model drafts labels.** Pick in P2: a strong model from a family different from the judge (the owner has a small paid budget for offline work).
5. ~~Reranker choice after CPU latency benchmark in P1.~~ Partly resolved 2026-12-02 (`docs/DEPLOYMENT.md`, "P1 model benchmark"): no local reranker fits Render free. Remaining choice: a hosted rerank API with a usable free tier, or offline-only reranking in the ablation.
6. **Code includes and API stubs** handling in the chunker, after inspecting raw markdown in P0.
7. **Smoke set size**, after free-tier call arithmetic in P2.

## Process note

After the plan is approved, the first step is to write the design doc into the new repo at `docs/superpowers/specs/2026-12-02-rag-eval-gate-design.md`, then produce the implementation plan with the writing-plans skill.

### Added 2026-12-02 (after Task 1 provider check)

8. **Eval budget is separate from the demo budget.** Groq limits apply per organization, so CI evals and the public demo share one 200,000 tokens/day pool. The P2/P3 nightly run (about 180 questions times about 5 calls) exceeds it by an order of magnitude. Before P2, decide the eval budget: the small paid offline key, Gemini free tier for judge calls, aggressive caching, or a mix. Worked out 2026-12-06 in `docs/EVAL_STRATEGY.md`: golden v0 has 100 items, so a full judged pass is 200 to 500 calls; OpenRouter's free tier cannot judge at 50 requests a day, but can at 1,000 a day after a one-time purchase of 10 credits (official limits page); the judge needs the owner's Gemini key, that purchase, or the paid key, with the nightly run judging a rotating quarter of the set.
9. **Confirm the Free-plan row** on the Groq console limits page (`console.groq.com/settings/limits`) when creating the key in Task 9; the docs table may show Developer-plan limits.

### Task 2 ingestion findings (FastAPI @ 7249dc2, 2026-12-02)

- 159 English markdown pages, about 1.57 MB in total.
- **Code includes**, three syntaxes, paths relative to `docs/en/`, pointing into `docs_src/`:
  - `{* ../../docs_src/first_steps/tutorial001.py hl[1] *}` (92 pages; optional `hl[...]` line highlights to ignore)
  - `{!> ../../docs_src/generate_clients/tutorial004.js!}`
  - `{!../../docs_src/templates/templates/item.html!}`
  The chunker resolves all three to fenced code blocks; a missing target becomes a `[missing code: <path>]` marker.
- **Explicit heading ids**: headings carry `{ #id }` suffixes, for example `## Additional Response with model { #additional-response-with-model }`. The chunker uses that id as the anchor and strips it from the heading text; headings without one fall back to slugify.
- **Repeated headings in one page** (release notes repeat `### Fixes` per version) would collide; anchors are deduplicated per page with `-1`, `-2` suffixes, GitHub style.
- **Ruling: exclude `release-notes.md` in P0.** It is 753 KB, about 48% of the corpus, and would dominate BM25 for generic queries. Keep it for P1, where it feeds version-pinned questions.
- **Ruling: exclude `reference/` in P0.** Its 22 pages are mkdocstrings stubs (`::: fastapi.APIRouter`, 19 KB total) whose real content lives in Python docstrings. Ingesting docstrings is a P1 option.
- Admonitions use `/// tip`, `/// note`, `/// warning` blocks; kept as plain text.

### P1 corpus inspection: Pydantic and Starlette (2026-12-02)

Inspected at the default branches (Pydantic `fe726a9`, Starlette `f921737`). Pin release tags for ingestion: latest at inspection were Pydantic `v2.14.4` and Starlette `1.10.0`; confirm the tag still exists when fetching.
- **Pydantic:** 91 markdown pages, about 740 KB of markdown.
  - `docs/api/` holds 36 mkdocstrings stubs (`::: pydantic...`, 77 KB). Exclude them, as with FastAPI `reference/`.
  - Content lives in `concepts/` (19 pages, 351 KB), `errors/` (102 KB, error-code catalogue), `examples/`, `integrations/`, `internals/`, and top-level pages.
  - Code is inline (731 fenced `python` blocks); no include directives.
  - Headings carry ids as `{#id}`, without the spaces FastAPI uses; the anchor parser must accept both forms.
  - Admonitions: `!!! note`, collapsible `??? api` and `??? example`, and `/// version` blocks; content tabs `=== "Name"`.
  - Jinja-style placeholders filled by a docs hook (`docs/plugins/main.py`): `{{ conversion_table_* }}`, `{{ schema_mappings_table }}`, `{{ version }}`, and `{{ pydantic_settings }}`, which pulls the whole pydantic-settings README from another repository. Ruling for P1: replace each placeholder with a visible `[generated content omitted: <name>]` marker; drop `concepts/pydantic_settings.md` if it is empty after that. Generating the conversion tables is a later option.
  - Site: `https://docs.pydantic.dev/latest/<path>/#<anchor>`.
- **Starlette:** 24 flat markdown pages, about 160 KB; inline code; no stubs, includes or placeholders. Site URL in `mkdocs.yml` is `https://starlette.dev`; verify the page URL form before building citations.

### P1a loader findings on real documents (2026-12-03)

Ran `python -m rag.ingest` on an arXiv PDF with an outline ("Attention Is All You Need", 15 pages), a one-page PDF without an outline, the FastAPI CORS page and the Wikipedia article on retrieval-augmented generation. Fixed, each with a failing test first:
- Inline elements (`<code>`, `<em>`) split HTML paragraphs into separate blocks.
- Heading permalink symbols (`¶`), Wikipedia edit links, language menus and print footers leaked into the text. They are now removed by class or id token (readability-style), unless the element wraps section headings; hidden and `aria-hidden` elements are removed too.
- PDF title fell back to the first outline entry ("Introduction"); it now falls back to the file name.

Known limits, not fixed:
- Text inside PDF figures is extracted as one word per line (attention-map labels in the arXiv paper). It adds noise to a few chunks.
- PDF page 1 of a paper sits under "Page 1" when the outline starts on a later page.
- Wikipedia citation markers (`[1][2]`) stay in the text.
- Two-column PDFs were not tested; reading order depends on pypdf.

### P1b chunking findings on real documents (2026-12-03)

Ran `python -m rag.ingest --compare` (size 256, overlap 32) on the FastAPI CORS and "Bigger Applications" pages, the arXiv "Attention" PDF and the Wikipedia RAG article, and compared the FastAPI pages again with code includes resolved (as the benchmark builds them).
- Heading-aware chunks never cross a section boundary. Fixed and recursive chunks cross one in most chunks (16 of 24 and 17 of 25 on "Bigger Applications"), so a chunk's anchor often names only part of what it holds. Hence the ablation rule: score span-based chunks by span overlap with the gold section, never by anchor.
- With code included, fixed chunks cut 3 code blocks on "Bigger Applications" where heading cuts 1 (a block longer than the size); at size 512 neither cuts any. Code splitting is a small-size problem, which the 256, 512 and 1024 ablation will measure.
- A FastAPI markdown file uploaded as-is keeps its `{* ... *}` include lines instead of code, because uploads have no repository to resolve them from. The benchmark build resolves them.
- Coverage counts section-body text only. Heading lines sit outside heading-chunk spans, but every heading chunk repeats its heading as a prefix, so counting them would wrongly show the heading strategy losing 1 to 4% of the text.
- The final review found the statistics quadratic on pathological 1 MB inputs (93 s on many tiny tables); they now use sorted spans and binary search. Chunk sizes are capped at 4096 tokens, pipes inside code or prose no longer count as tables, and overlap never produces a chunk contained in the previous one.
- Defaults: size 500 tokens and no overlap for the CLI and the live demo (unchanged from P0); the ablation picks the final values.

### P1c dense retrieval findings (2026-12-03)

- Spot check, anecdotal (16 questions, judged by reading the pages; P1d replaces it): for 8 questions phrased without the docs' words, BM25 found a right page in its top 4 for 5, hybrid for 8 (for "protect an endpoint so only logged-in users can call it", any page under `tutorial/security/` counts). The 5 smoke questions still pass with hybrid (model test).
- Nonsense gate: with bge-small and the query instruction, nonsense reached a top cosine of 0.617 ("asdf qwer zxcv") while real questions started at 0.663, so `MIN_DENSE_SCORE` is 0.64, not the planned 0.5. The margin is thin and was tuned on the same questions.
- Corpus vectors take 714 s and peak at 1252 MB locally on one thread, which confirms they must be built offline. The parity check compares the deployed model's embedding of chunk 0 with the committed row, because the image downloads the model at build time without a pinned revision.
- The corpus contains internal pages (`_llm-test`, translation guides) that surface for vague queries. Candidates for exclusion when the golden set shows they hurt.
- Semantic chunking at size 256 makes many tiny chunks (as small as 1 to 2 tokens; 80 chunks on the arXiv PDF against 39 to 48 for the others) because it has no minimum size. Left as is so the ablation shows it; a minimum-size merge is the obvious fix if semantic is kept.
- Chosen: numpy dot product instead of FAISS (1193 vectors), BGE's query instruction on, passages embedded as heading path plus text (the same text BM25 indexes).
- When a vector store becomes necessary: brute-force numpy search fits Render free up to roughly 50k to 100k chunks (100k x 384 float32 is about 150 MB, and each query scans all of them at 0.1 CPU). Uploads force a store earlier than size does: Render's free disk is wiped on every deploy and restart, and uploads need adds, deletes and per-upload filtering. Plan: keep the benchmark corpus as the committed, hash-keyed numpy artifact (eval and deploy parity); hold Lab uploads in memory with a time limit and size caps; move to pgvector (Neon or Supabase free) or Qdrant Cloud free once uploads must persist or the corpus passes about 50k chunks. `DenseIndex.search(vector, k, project)` is the only interface `HybridRetriever` uses, so the backend can change without touching fusion or the fallback. Embedding uploads on 0.1 CPU is the harder limit (714 s for 1193 chunks locally).

### P1d golden set and retrieval metrics findings (2026-12-03)

Golden v0, 94 reviewed questions after 6 rejections (84 answerable); labels reviewed by a fresh Claude opus agent, not a human (D18). Intervals are 95% bootstrap; differences are paired by question.

- Hybrid beats BM25 on both splits: recall@4 +0.170 [+0.064, +0.298] on dev and +0.108 [+0.027, +0.216] on test. This confirms the P1c spot check with a measured margin.
- Dense alone cannot be separated from hybrid on recall (dev +0.000 [−0.085, +0.085], test −0.027 [−0.162, +0.081] for hybrid minus dense), and on dev dense ranks the gold section higher: MRR@10 hybrid minus dense −0.083 [−0.155, −0.017]. On test the MRR gap is −0.057 [−0.149, +0.032]. Hybrid finds all sections of multi-hop questions more often (test 3 of 6 against 0 of 6 for dense; too few to separate). Equal-weight RRF lets weaker BM25 ranks push good dense hits down. Not changed in P1d: P1e's fusion stage (Qdrant fusion, our RRF, dense alone) decides on dev with the D17 rule.
- Chunking (dev): on recall@4 no config beats the served heading chunker with hybrid. Recursive at 256 tokens is worse (−0.106 [−0.191, −0.021]); fixed at 256 is borderline worse (−0.043 [−0.106, +0.000]); 512-token fixed and recursive tie. On ranking, recursive at 512 is borderline better (MRR@10 +0.085 [−0.004, +0.179], nDCG@10 +0.071 [−0.007, +0.153]): not separated, so heading stays, and P1e retests recursive-512 on dev. Three of the four span configs raise BM25 recall@4 from 0.660 to 0.745 (paired against heading/BM25 +0.085 [0.000, +0.191]; recursive-256 +0.021 [−0.064, +0.128]), not separated either, and the gain does not carry into the hybrid.
- The nonsense gate (`MIN_DENSE_SCORE` 0.64) stops none of the 10 unanswerable questions: their top dense cosine is 0.711 to 0.826, well above the gate. It only stops gibberish. Abstention on real but unanswerable questions must come from the generator (P2 abstention metric).
- Model review (D18), done by two fresh opus agents of 50 items each: 50 accepted, 44 corrected (27 with alternative gold sections added, 17 with a fixed question or gold), 6 rejected, all multi-hop items that one page answers alone. The two reviewers differed in style: the first added alternatives freely (23 of 50), the second more often narrowed the question so that only same-split sections answer it (14 fixes). Single-hop golds may only list sections of the item's own split, so a question also answered on a page of the other split undercounts recall; the second reviewer's rewording removes that, the first's adds do not test for it. A human pass would settle both.
- Gold hits: the per-PR check scores the served chunks, which have no spans, by anchor equality; the ablation rebuilds every config from the raw docs with spans and scores by overlap. The rebuilt heading chunks match `data/chunks.jsonl` (same digest), and the heading rows of the ablation equal the per-PR run, so the two rules agree on the served configuration.
- Cost: the ablation embeds 4,250 chunks across five configs in 516 s on all laptop cores with a cold cache, 4 s with the sqlite cache warm (`.cache/embeddings.sqlite`, 9 MB). The per-PR check embeds only the questions.

### P1e Qdrant backend findings (2026-12-03)

Qdrant (qdrant-client 1.20.0) runs in-process from a local folder (`.qdrant/`), with no server and no Docker, behind the same interface as the numpy search (`rag/qdrant_store.py`). Measured on golden v0 dev (47 answerable questions; labels reviewed by a model, not a human, D18).

- Parity is exact: Qdrant dense search and numpy dense search rank the same chunks for every dev question, and so do BM25 plus Qdrant dense fused by our RRF against the served hybrid. On the committed vectors used as queries, 50 sampled rows give the same top 10 (tie-aware). The `qdrant-dense` and `qdrant-ours` rows of `evals/results/qdrant-dev.json` therefore equal `dense` and `hybrid` metric for metric.
- Fusion inside Qdrant (`Qdrant/bm25` sparse vectors plus dense, RRF, sparse first as lexical is in the served hybrid) cannot be separated from bm25s plus our RRF: recall@4 −0.021 [−0.064, +0.000], MRR@10 −0.004 [−0.045, +0.033], nDCG@10 −0.002 [−0.036, +0.032], recall@10 +0.021 [0.000, +0.064]. Multi-hop all-gold@10 is 2 of 8 against 3 of 8. The two sparse models tokenize differently: `Qdrant/bm25` drops words such as "same", "more", "just", "own" and "don't" that bm25s keeps, and uses fastembed's default average length of 256 rather than the corpus mean. Either can serve; the bake-off (part 2) picks the sparse model.
- Qdrant's RRF counts ranks from 0, so `Rrf(k=61)` equals our RRF with k=60, and it breaks ties by prefetch order, so the sparse prefetch goes first to match `rrf([lexical, semantic])`. Both are pinned in tests, verified in local mode (qdrant-client's Python implementation); the server's implementation is checked when a server or Qdrant Cloud exists. A first version put the dense prefetch first; the final review caught it.
- Ties: Qdrant returns equal scores in reverse id order, numpy in chunk order. Comparisons are tie-aware; no dev question changed because of it.
- Local mode ignores payload indexes (it warns; the build silences the warning, and a server or Qdrant Cloud uses the `project` index). A local folder takes a single-process lock: a second process gets a one-line error naming the folder.
- Query latency on the laptop, one ONNX thread, 156 timed queries, query embedding included, **in-process local mode with exact search** (says nothing about Qdrant Cloud, where the network round trip dominates): numpy dense p50 17.9 ms / p95 23.7 ms, Qdrant dense 20.8 / 26.6, served hybrid 19.5 / 27.4, BM25 plus Qdrant dense with our RRF 20.8 / 26.0, Qdrant fusion 59.1 / 68.0 (one batch of three queries plus the sparse query embedding).
- Building the collection from the committed vectors takes 13 s, including the sparse embedding of 1,193 chunks; the folder is 6.8 MB. Dense vectors are never re-embedded, and the build checks count and parity after writing.
- The live service does not change in this part: the image does not install the `qdrant` extra. Switching it to Qdrant Cloud, and removing the numpy search from serving, is the hosting step (`docs/DEPLOYMENT.md`, "Switching to Qdrant Cloud").

### P1e bake-off findings (2026-12-04)

Staged bake-off (`python -m evals.bakeoff`, results in `evals/results/bakeoff-dev.json` and `bakeoff-test.json`): dense models alone, sparse models alone, the two stage winners fused, then rerankers on the fused top 20. Every stage is chosen on golden v0 dev (47 answerable questions; labels reviewed by a model, not a human, D18) with the D17 rule, fixed before the run: a candidate is beaten only when another is better on recall@4 by a paired bootstrap interval that excludes 0, and the cheapest unbeaten candidate wins (local CPU, then local GPU, then free hosted, then paid; then model size). No correction for multiple comparisons is applied, so a lone "separated" result among many rows would deserve suspicion. One occurred: SPLADE++ beats `Qdrant/bm25` in the sparse stage. It changes no choice, because neither beats bm25s, the cheaper winner.

- **Dense: bge-small (the served model) wins.** No candidate beats it. granite-small-r2 has the highest recall@4 (0.872 against 0.830, paired +0.043 [0.000, +0.106]), but the interval touches 0, and its MRR@10 is lower (0.716 against 0.750). embeddinggemma (0.851) and Qwen3-4B (0.830) on the laptop GPU are not better either. Qwen3-0.6B is the weakest (0.766) and costs 372 ms per query (p50) on one CPU thread against 18.9 ms for bge-small. OpenAI text-embedding-3-small was not run (no key; the paid reference is optional). OpenRouter's free Nemotron (`nvidia/nemotron-3.5-embed-1b:free`) could not be scored: its content screening refused an ordinary FastAPI docs chunk (`advanced/additional-responses.md#combining-information`, HTTP 422 "input rejected by content safety screening") while accepting its neighbours. A free endpoint that refuses benign documentation, and would screen user questions the same way, is unusable for serving here regardless of quality.
- **Same model, two runtimes.** Qwen3-0.6B gives the same recall@4 in fastembed (CPU) and Ollama (GPU); MRR@10 differs slightly (0.667 against 0.648), consistent with small numeric differences between the ONNX and GGUF builds.
- **Sparse: bm25s (served) wins.** SPLADE++ has the highest recall@4 (0.745 against 0.660, paired +0.085 [−0.021, +0.191]) but is not separated and costs 99 ms per query against 0.1 ms. miniCOIL (0.702) and `Qdrant/bm25` (0.660) are not better.
- **Fusion: dense alone wins over dense plus bm25s.** Recall@4 is equal (0.830 both), and dense alone ranks the gold section higher (MRR@10 0.750 against 0.667), so the cheaper pipeline wins. The trade-off: on the test split, hybrid finds every section of 3 of 6 multi-hop questions in its top 10, dense alone 0 of 6. At depth 4 both find 0 of 6.
- **Rerank: none wins.** The cross-encoder (bge-reranker-v2-m3, int8) raises recall@4 to 0.872 (+0.043 [−0.043, +0.128], not separated) at about 52 s per query (p50) on one CPU thread for 20 candidates; ColBERT (answerai-colbert-small) lowers it to 0.809 at 165 ms for the whole query (149 ms for the rerank alone). Rerank latencies come from one pass over 20 questions, so their p95 is coarse. D15 stands: no reranker in the live demo.
- **Test split, run once on the chosen pipeline** (dense bge-small, no fusion, no reranker) against the served hybrid: recall@4 0.865 against 0.838, chosen minus served +0.027 [−0.081, +0.162]; MRR@10 +0.057 [−0.032, +0.149]; nDCG@10 +0.021 [−0.048, +0.093]. The dev choice holds up on test but is not shown better than what is served.
- **Nonsense gate.** For every dense model, the top cosine of unanswerable questions overlaps that of answerable ones (bge-small: answerable 0.658 to 0.918, unanswerable 0.711 to 0.826; embeddinggemma 0.398 to 0.792 against 0.551 to 0.670). No similarity cutoff can make the system abstain on real but unanswerable questions; abstention must come from the generator (P2).
- **Consistency.** The bake-off's bge-small row ranks the same chunks as the earlier retrieval runner for all 52 dev questions, and its served-hybrid row equals the served hybrid, so the new harness measures what was measured before.
- **Cost of running it.** Corpus embedding: seconds for the small fastembed models, about 50 minutes for Qwen3-0.6B on four CPU threads, 1 to 4 minutes per Ollama model on the GPU (6 GB card, 2,048-token context so every model stays fully on the GPU). The embedding cache holds every candidate's vectors (52 MB), so a rerun only scores. Each run re-embeds one cached document and one cached question without the cache and refuses the model if either differs; the question check matters because re-chunking can turn the document check into a fresh cache miss that compares the new model with itself. The rerank stage took about an hour, almost all of it the cross-encoder.

Decision for the hosting step (Claude, 2026-12-04, owner away and asked for decisions to be taken): serve **dense alone with bge-small** from Qdrant Cloud, keeping BM25 only as the fallback when the dense model or Qdrant fails. This follows the rule fixed before the results. Cost if wrong: multi-hop questions that need two pages lose the second page more often (3 of 6 against 0 of 6 at depth 10 on test, too few questions to separate). Revisit when the P2 golden set adds multi-hop questions and human labels.

### Qdrant Cloud check (2026-12-04)

The owner created the free cluster (AWS `ap-northeast-2`, Seoul). `python -m rag.qdrant_index --env-file .env` uploaded the 1,193 points and passed the count and parity checks.
- Dense search on the cluster ranks the same chunks as numpy for all 52 dev questions, and so does BM25 plus cluster dense fused by our RRF. These are the systems the hosting step can serve.
- Qdrant's own server-side fusion (`qdrant-hybrid`) orders 25 of 52 questions differently from local mode, with the same top-10 set on 49; metrics are within 0.003. The local mode's fusion is a Python reimplementation, so the server is the reference. It is not on the serving path (the bake-off chose dense alone).
- Search latency from the laptop in India, query embedding excluded: p50 123.8 ms, p95 124.9 ms over 52 queries, almost all network round trip. From Render the figure depends on the Render region; measure it there before switching.
- qdrant-client warns that it cannot read the server version (the free cluster does not expose it to the key); results are unaffected.

### P1e part 3: serving from Qdrant Cloud (2026-12-04)

The backend now serves dense retrieval alone from Qdrant Cloud (`RETRIEVAL=dense`), with BM25 as the fallback, as the bake-off decided. The numpy matrix is no longer searched in serving; the committed vectors are read only to check that Qdrant's point 0 matches the committed row. `RETRIEVAL=hybrid` still works and also reads Qdrant.
- Eval/deploy parity: the CI gate now runs a `served` system built by the same class and settings as the backend. CI has no Qdrant key (fork pull requests never will), so `served` searches the committed vectors there; this is sound because Qdrant Cloud and numpy rank identically on all dev questions. On the full golden set `served` ranks exactly as plain dense search: the BM25 fallback below `MIN_DENSE_SCORE` never triggers on a real question. The baseline was regenerated in its own commit; the bm25, dense and hybrid rows did not change.
- Failure behaviour: the store opens in the background with a 5 s client timeout; a failed open leaves BM25 serving until the next restart (Render restarts idle services), and a failed query falls back to BM25 for that query.
- Cost: about 36 MB more memory (qdrant-client), a network round trip per query (124 ms from India to the Seoul cluster), and a dependency on a free cluster that a daily job keeps awake.

### D26. Add what an enterprise deployment would need, within the free host
Decided 2026-12-11 by the owner ("work on missing enterprise things"), amending the plan's non-goal of access control and multi-tenancy. The order: request tracing; access control with filtering before ranking, on a small synthetic internal document set so the public corpus and its gate numbers do not change; a corpus update pipeline; an uptime probe; a local load test; and a written account of what a real deployment would change. Not changed: the free host (D13), and anything that needs an account or a hand label, which stays the owner's. This does not make the project enterprise software, and nothing should say it is.

### D27. Sign-in and restricted documents
Decided 2026-12-11. The owner chose real sign-in over a demo role switch. Anonymous behaviour does not change, and the restricted documents are an invented company handbook (`data/internal/`).

- **Provider-neutral OpenID Connect.** The server verifies an RS256 access token against the configured issuer, audience, expiry and key address, and reads one claim for the role. The site signs in with PKCE (`oidc-client-ts`) and holds the token in memory. Sign-in is off until its settings exist. Auth0 is the suggested provider; its role feature is a paid one, so the role is set by an administrator in the user's `app_metadata` and copied into the token by an Action.
- **A separate index, not a filter on the shared one.** The restricted documents have their own chunks, vectors and BM25 statistics, searched only for a verified member. A public search therefore cannot return them, their words shift no public score, and the public corpus, its Qdrant collection, its caches and its gate numbers are unchanged. D26 said "filtering before ranking"; a separate index does that more strictly.
- **Merging for a member.** With dense retrieval on both sides, both scores are cosines from the same model, so the lists are merged by score and a restricted passage enters only when it scores higher than a public one. With 0.64 as the only test, 7 of 100 golden questions would have taken half their passages from the handbook; none of the 100 has a handbook passage scoring above its fourth public one. Five questions written for the handbook all find it first; of eight that do not name it, six find it. The numbers are small and anecdotal. When either side falls back to BM25, or in hybrid mode, the lists are fused by rank and half a member's passages can come from the handbook.
- **A bad token is refused (401), not treated as anonymous**, so a broken setup is noticed.

What this does not do: the handbook files are in the public repository, so the control protects the retrieval path of the running service, not the text. A removed role keeps working until the token expires. Logs record the access level, never who asked, so there is no per-user audit trail. Rate limits are still per address.

### D28. Corpus updates are reported automatically and applied by hand
Decided 2026-12-11. The corpus is pinned to one upstream commit, and gold labels, committed answer caches, baselines and saved answers all depend on it. An automatic bump would break labels that only the owner can redo and spend quota shared with the demo. So `evals/update_corpus.py` automates the comparison and the rebuild, and a person decides when to apply it. Vectors are re-embedded in full: it takes seconds at this size, so there is no incremental cache. Each corpus build already has its own Qdrant collection, which makes the switch and the rollback safe.

### D29. A rare uptime probe, a local load test, and a written readiness account
Decided 2026-12-11, completing D26.
- **Probe:** a scheduled GitHub workflow asks `/health` and the home page every six hours and fails unless the backend serves dense retrieval within about four minutes. It sends no question. It is deliberately rare: the free instance sleeps after 15 idle minutes, and probing more often would keep it awake, spending the 750 monthly hours to hide the cold start instead of showing it. It shows that the demo wakes and serves, not continuous uptime.
- **Load test:** local only, real app and retrieval, fake model. Load on the public demo would spend the shared model quota and could get the free service suspended.
- **Account:** `docs/PRODUCTION_READINESS.md` states what is missing, so nothing has to claim the project is production software.

### D30. Attached documents are answered once and never kept; saving is for staff only
Decided 2026-12-11, at the owner's request that the assistant not be limited to the FastAPI documentation.
- **Attach (built):** anyone can attach a file or a public link in the assistant. The question searches only that document, which stays in the Lab's memory for up to an hour. Passages go to the model provider, and the screen says so. The answer has no rating button and is not kept, so nothing from an upload reaches the feedback store.
- **Search:** a document that fits the model's context is sent whole and labelled `whole`; a longer one is searched by keywords (BM25). The measured retrieval results do not apply to attached documents, and the screen says so.
- **Prompt:** the documentation prompt is unchanged, because the smoke gate replays answers keyed on it. Attached documents have their own prompt and refusal sentence.
- **Save to a library (not built):** signed-in staff only, in a Qdrant collection separate from the evaluated one. Public saving is rejected: any visitor could change what other visitors' answers cite, or fill the free cluster. It stays off in production until sign-in is configured.
