# Evaluation strategy

This is the part of the project that carries the portfolio value. Everything here must be reproducible with one command.

## Golden dataset

Categories
- single-hop: answer lives in one section.
- multi-hop: answer needs several sections; gold is a set. Report both "all gold found" and "any gold found".
- version-pinned: about behavior that changed recently, to defeat memorization.
- unanswerable: about things absent from the pinned docs; tests abstention.
- injection: retrieved text contains malicious instructions.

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

## Retrieval metrics (deterministic, no LLM)

recall@k, MRR, nDCG@10, plus "all gold found" for multi-hop. Reported with bootstrap confidence intervals. These run on every PR.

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

The chat UI sends thumbs feedback to `/feedback`, which tags the Langfuse trace. `evals/promote_failure.py` exports flagged traces as candidate golden cases for human review. Reviewed cases join the next golden version.

## Dev-only questions (eval integrity)

Retrieval was tuned in P0 against the five questions in `tests/test_retrieval_smoke.py` (path parameters, query parameters, CORS, background tasks, response status code). Those questions and close paraphrases of them are dev-only: they must never enter the held-out test split, or test numbers will overstate real performance.
