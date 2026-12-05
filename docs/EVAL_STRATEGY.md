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

Guards
- Hard cost guard: maximum LLM calls and tokens per run; exceeding it aborts the run and fails closed.
- Cache key: hash(prompt, model, params). Smoke-set cache is committed so PRs replay without hitting rate limits.
- Honest limit: a 30-question smoke gate catches only large regressions. The nightly run is the real gate for mid-size drops. State this in the README.

Free-tier arithmetic (do in P2, before fixing smoke size): nightly calls are roughly 180 questions times (1 generation plus about 4 judge tasks) plus retries, so 1000 or more calls. Compare to the current per-day request and per-minute token limits of Gemini and Groq; split judge load across providers if needed.

Flake check before declaring P3 done: rerun the gate 10 times on a neutral change; require zero false failures.

## Failure-to-eval loop

The chat UI sends thumbs feedback to `/feedback`, which stores the server's own record of the rated answer (question and answer redacted) in the Qdrant Cloud collection `feedback-v1` (Langfuse is not set up; see `docs/DEPLOYMENT.md`, "Stored feedback"). `python -m evals.promote_failure --env-file .env` appends new thumbs-down answers to `evals/golden/candidates.jsonl`, skipping ratings already exported and questions the golden set already has. Each candidate keeps what was retrieved and cited, flags abstentions and redacted questions, and has an empty `gold` list with `label_origin` `human_written`: the owner labels the gold sections (or marks the item unanswerable) and picks the split, and accepted items join the next golden version. No model drafts these labels, so they are independent of the P2 judge. The candidates file holds visitor text, so it is git-ignored and never committed; only items the owner has reviewed and rewritten enter the public golden set. Candidates matching the dev-only questions (the homepage examples) are flagged `dev_only` and must not go to the test split.

## Dev-only questions (eval integrity)

Retrieval was tuned in P0 against the five questions in `tests/test_retrieval_smoke.py` (path parameters, query parameters, CORS, background tasks, response status code). Those questions and close paraphrases of them are dev-only: they must never enter the held-out test split, or test numbers will overstate real performance.
