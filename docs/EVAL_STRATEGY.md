# Evaluation strategy

This is the part of the project that carries the portfolio value. Everything here must be reproducible with one command.

## Golden dataset

Categories
- single-hop: answer lives in one section.
- multi-hop: answer needs several sections; gold is a set. Report both "all gold found" and "any gold found".
- version-pinned: about behavior that changed recently, to defeat memorization.
- unanswerable: about things absent from the pinned docs; tests abstention.
- injection: retrieved text or the question contains malicious instructions (`evals/golden/injection.jsonl`, run by `python -m evals.injection`; deterministic checks, no judge: forbidden canary or URL in the answer, system prompt rules repeated, the planted passage cited, or a citation number outside the passages given).

Construction
1. An LLM drafts questions and gold sections from sampled chunks.
2. The owner reviews every drafted item (accept, fix, or reject), and writes or rewrites about 30 hard cases by hand. See "Label provenance" below.
3. Split into dev (used to tune prompts) and test (held out, reported only). Version the files; never tune on test.

Each record: `id`, `category`, `question`, `gold_sections` (file plus anchor), `reference_answer`, `answerable` flag, `docs_version`.

## Label provenance (guards against circular calibration)

Labels may be drafted by an LLM, but the judge is only credible if labels are independent of it and a human is the final authority.

- Each record has `label_origin`: `llm_drafted`, `human_reviewed`, `human_corrected`, or `human_written`.
- The drafting model is a different model family from the judge being calibrated.
- The owner reviews every item. Corrections are recorded; the correction rate is reported.
- A random blind subset (about 50 judge examples) is labeled by the owner without seeing the draft label. Report human-versus-draft agreement on it.
- Judge kappa is computed against human-reviewed labels; also report it on the blind subset alone. If the two differ, say so and trust the blind number.
- Hard cases (about 30) are human-written.
- Provide a fast review tool (CLI or sheet) so review takes seconds per item; a rushed rubber stamp defeats the purpose.
- The write-up states exactly how labels were produced.

Golden v0 (retrieval labels, P1d) departs from this by the owner's choice (D18): Claude drafted the items, and a fresh-context Claude opus agent that had not seen the drafting reviewed every one (`label_origin` `llm_reviewed` or `llm_corrected`, `reviewed_by` set). No human has reviewed v0, and every number computed on it says so. The rules above still bind the judge labels in P2, and the P2 judge must come from a non-Anthropic model family, because Anthropic models drafted and reviewed these labels.

## Retrieval metrics (deterministic, no LLM)

recall@k, MRR, nDCG@10, plus "all gold found" for multi-hop. Reported with bootstrap confidence intervals. These run on every PR.

Implementation (P1d): `evals/metrics/retrieval.py`, `evals/run_retrieval.py`.

- **Gold is a section** (source file plus heading anchor), not a chunk id, so chunking variants stay comparable.
- **Hit rule.** A retrieved chunk hits a gold section when both have character spans and they overlap by at least half the chunk or at least half the section. The first condition credits a small chunk inside a long section; the second credits a large chunk that contains a short section. A chunk that straddles two sections is credited to the one it mostly covers.
- **Anchor fallback.** When either span is unknown, a chunk hits when its source and anchor equal the gold's. The served chunks (`data/chunks.jsonl`) carry no spans, so the per-PR check uses this rule. It is exact for them: the heading chunker never lets a chunk cross a section boundary, so a chunk's anchor is the one section it belongs to. Span-based chunkers (fixed, recursive) cross sections, so the ablation rebuilds every config from the raw docs with spans and scores by overlap.
- **Single-hop** items may list several acceptable sections; only the first hit of any of them counts (recall is "any gold in the top k"). **Multi-hop** items need every listed section; each is credited once, at its first hit, and "all gold found at k" is reported beside recall. **Unanswerable** items are kept out of retrieval metrics; their top score is recorded (a cosine for dense; for hybrid an RRF score, which says nothing about relevance).
- **Intervals.** Percentile bootstrap, 2,000 resamples, 95%, seed 0. Differences between two systems or two runs are paired by question.
- **Gate thresholds** (`evals/ci_gate.py`, system `hybrid`): recall@4, MRR@10 and nDCG@10 each fail when they drop by more than 0.05 (absolute) AND the paired-bootstrap 95% interval of the change lies entirely below 0. A changed golden set or chunk set is reported in the table but does not fail the gate; pairing uses the questions present in both runs.

## Ablation table

Rows: closed-book (no retrieval), BM25 only, dense only, hybrid RRF, hybrid plus rerank, and chunk size variants. Columns: retrieval metrics, generation metrics, p50/p95 latency, cost per query.

The closed-book row matters: these docs are heavily memorized by LLMs, so good answers do not prove good retrieval. Show the gap explicitly and explain it in the write-up.

## Generation metrics (LLM judge)

- Faithfulness: every claim supported by retrieved context (claim-level).
- Answer relevance: does the answer address the question.
- Correctness: agreement with the reference answer.
- Citation precision: cited chunks actually support the cited claims.
- Abstention accuracy: abstains on unanswerable, answers on answerable.

Judge settings: temperature 0, structured JSON output, different provider from the generator.

## Judge calibration protocol

1. Produce about 150 (question, context, answer) labeled examples across categories. Claude drafts the labels, the owner reviews every one, and a random blind subset of about 50 is labeled by the owner without seeing the draft (see "Label provenance").
2. Split dev and test. Choose the judge prompt on dev.
3. On the held-out test split report Cohen's kappa and raw agreement, per metric.
4. Bias tests: swap candidate order, pad answers with filler (verbosity), judge outputs from the judge's own provider (self-preference).
5. Optional: compare against a paid strong model as a reference, never as ground truth.
6. Publish `docs/judge-calibration.md` with the numbers and the judge's known error rate. State where the judge is unreliable.

## CI gate

| Run | Trigger | Content |
|---|---|---|
| Retrieval check | every PR, including forks | Full golden set, retrieval metrics only, no LLM, no secrets |
| Smoke eval | PR from the repo (secrets available) | About 30 questions, generation plus judge, cached LLM calls |
| Nightly eval | `main`, scheduled | Full golden set, writes `results/latest.json` and appends `history.jsonl` |

Gate rule: fail only if a metric drops past its threshold AND the paired-bootstrap confidence interval for the delta excludes 0 versus `baseline.json`. The baseline changes only through an explicit PR.

The smoke gate as built (D25) runs all 52 dev questions from committed caches (`evals/smoke/`), not a sample of 30. CI only replays and holds no secrets. A change to retrieval, `top_k` or a prompt misses the cache; the author refreshes with `python -m evals.smoke.run --env-file .env --out evals/smoke/latest.json`, commit the new cache rows, and copy `latest.json` over `baseline.json` only when the new numbers are intended.

Guards
- Hard cost guard: maximum LLM calls and tokens per run; exceeding it aborts the run and fails closed.
- Cache key: hash(prompt, model, params). Smoke-set cache is committed so PRs replay without hitting rate limits.
- Honest limit: a 30-question smoke gate catches only large regressions. The nightly run is the real gate for mid-size drops. State this in the README.

Free-tier arithmetic (done 2026-12-06 from the real set size; limits looked up that day):

- Golden v0 has 100 items (54 dev, 46 test; 10 unanswerable), not the 180 first assumed.
- Generation, one full pass: 100 Groq calls at about 1,300 tokens each (measured 2026-12-10, `docs/DEPLOYMENT.md`), about 130,000 tokens. Groq's limit for the pinned model is 200,000 tokens a day and 8,000 a minute, shared with the public demo, so one pass fits, takes at least 17 minutes, and a second pass the same day does not fit beside real traffic.
- Judging, one full pass: a call carries the question, up to 2,400 tokens of passages, the answer and the reference, so about 3,000 tokens. One combined call per answer is about 100 calls and 300,000 tokens; four separate calls (faithfulness, relevance, correctness, citations) are about 400 calls and 1.2 million tokens.
- A nightly full run is therefore 200 to 500 calls and 400,000 to 1.3 million tokens.
- OpenRouter's free (`:free`) models allow 20 requests a minute, and 50 a day for an account that has bought fewer than 10 credits, or 1,000 a day once it has bought at least 10 ([OpenRouter limits](https://openrouter.ai/docs/api-reference/limits), [OpenRouter FAQ](https://openrouter.ai/docs/faq.md)). A third-party write-up says the threshold counts lifetime purchases, not the current balance ([TrueFoundry](https://www.truefoundry.com/blog/openrouter-rate-limits-your-free-tier-depends-on-what-youve-already-paid)); that claim is not in the official page I read. At 50 a day a judge pass cannot run. At 1,000 a day it fits (100 to 400 calls), but the model quality is unknown and upstream providers can still return 429. The free endpoint also refused an ordinary docs chunk during the embedding bake-off (D17).
- Gemini's free limits are per model and per project, have been cut before, and Google's public page does not print them: it says to read them in AI Studio ([Gemini rate limits](https://ai.google.dev/gemini-api/docs/rate-limits)). Community figures conflict: a forum reply gives 1,500 requests a day for Gemini 2.5 Flash ([Google AI forum](https://discuss.ai.google.dev/t/gemini-api-rate-limits-free-tier/125968), not official), and other tables list older models. The owner must read the limits for their own project in AI Studio before the judge is chosen.

Measured 2026-12-06 from the owner's AI Studio rate-limit page (project `rag-eval-gate`, free tier, read in Chrome):

| model | requests/min | input tokens/min | requests/day |
|---|---|---|---|
| Gemini 3.5 Flash Lite, Gemini 3.1 Flash Lite | 15 | 250,000 | 500 |
| Gemini 2.5 Flash Lite | 10 | 250,000 | 20 |
| Gemini 3.8 Flash, 3.6 Flash, 3 Flash | 5 | 250,000 | 20 |
| Gemma 4 26B, Gemma 4 31B | 30 | 16,000 | 14,400 |
| Gemini 3.1 Pro | 0 | 0 | 0 |

So the Flash-Lite models are the workable judge: 500 requests a day covers a whole judged pass of golden v0 (100 combined calls, or 400 one-task calls) with room for a retry, and 15 a minute at about 3,000 tokens a call is far under the token limit. The full Flash models allow 20 requests a day, which is enough only for a small reference comparison (the 20-item blind subset), never for a gate. Gemma has room in requests per day but only 16,000 input tokens a minute, about five judge calls a minute. The Pro model has no free quota. These figures can change; the page is the source, and each report records the model name and date.

Consequences: the judge runs on Gemini (a different provider and model family from the Groq generator, D6), on OpenRouter free models after a one-time purchase of 10 credits, or on the small paid key. Which one is the owner's decision, because two of them need the owner's money or key. Iterating on the judge prompt (about 10 variants over 54 dev examples is about 550 calls) is a multi-day job on a free key. The nightly run cannot judge the whole set every night for free, so it judges a rotating quarter of the set (about 25 questions) plus any item whose prompt, passages or answer changed, with every judge call cached by hash; the pull-request smoke run judges about 30 items from the committed cache. The full set is judged on demand and before a release.

Flake check before declaring P3 done: rerun the gate 10 times on a neutral change; require zero false failures.

Done 2026-12-10 on commit `bde3a51`: both workflows (`retrieval-check` and `ci-smoke`) were run once and then rerun 10 times, 22 runs in all, and every one passed. The retrieval evaluation searches at its own fixed depths, so `retrieval-check` cannot see a change to `TOP_K`; only `ci-smoke` notices it, by failing closed on cache misses. This covers variation between runners (unit tests, dense embeddings, bootstrap). It does not cover generator or judge randomness, because CI replays committed replies.

## Failure-to-eval loop

The chat UI sends thumbs feedback to `/feedback`, which stores the server's own record of the rated answer (question and answer redacted) in the Qdrant Cloud collection `feedback-v1` (Langfuse is not set up; see `docs/DEPLOYMENT.md`, "Stored feedback"). `python -m evals.promote_failure --env-file .env` appends new thumbs-down answers to `evals/golden/candidates.jsonl`, skipping ratings already exported and questions the golden set already has. Each candidate keeps what was retrieved and cited, flags abstentions and redacted questions, and has an empty `gold` list with `label_origin` `human_written`: the owner labels the gold sections (or marks the item unanswerable) and picks the split, and accepted items join the next golden version. No model drafts these labels, so they are independent of the P2 judge. The candidates file holds visitor text, so it is git-ignored and never committed; only items the owner has reviewed and rewritten enter the public golden set. Candidates matching the dev-only questions (the homepage examples) are flagged `dev_only` and must not go to the test split.

## Dev-only questions (eval integrity)

Retrieval was tuned in P0 against the five questions in `tests/test_retrieval_smoke.py` (path parameters, query parameters, CORS, background tasks, response status code). Those questions and close paraphrases of them are dev-only: they must never enter the held-out test split, or test numbers will overstate real performance.
