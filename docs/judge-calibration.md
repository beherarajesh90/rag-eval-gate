# Judge calibration (interim: measured against LLM labels, no human review)

This is the first calibration of the answer judge. It is **not** a human calibration. The reference labels were written by Gemma 4 31B, not by a person (D21), so every number below means "agreement with another model's labels". The owner's hand check on a sample is what would turn this into a human-calibrated claim, and this page will be redone then.

## Setup

- **Examples:** 122 answers from the served system (80 real, 42 deliberately flawed), split 62 dev and 60 test. See `docs/EVAL_STRATEGY.md` and the WORKLOG for how they were built.
- **Reference labels:** Gemma 4 31B (`gemma-4-31b-it`), labelled once with the judge's own prompt and frozen. They are kept out of the human label field.
- **Judge:** a Gemini Flash-Lite model, temperature 0, one call per answer returning three yes/no verdicts (faithful, correct, citations_ok) after listing its evidence. The prompt is frozen at digest `9f8cbff` and was not tuned against any labels.
- **Model choice:** made on dev only, by kappa, between `gemini-3.1-flash-lite` and `gemini-3.5-flash-lite`. The winner was then run once on test.
- **Intervals:** 95% bootstrap over examples (2,000 resamples). With 60 to 62 examples they are wide.

## Dev: choosing the model

| Metric | 3.1 Flash-Lite kappa | 3.5 Flash-Lite kappa |
|---|---|---|
| faithful | 0.63 [0.44, 0.81] | 0.35 [0.16, 0.55] |
| correct | 0.90 [0.72, 1.00] | 0.72 [0.45, 0.93] |
| citations_ok | 0.39 [0.16, 0.62] | 0.19 [0.00, 0.41] |

`gemini-3.1-flash-lite` has the higher kappa on every metric, so it is the judge. The intervals overlap, so this is modest evidence, not a proven gap. The 3.5 model also needed 6 retries on 62 calls and the 3.1 model none.

## Test: the chosen judge, run once

| Metric | Agreement | Kappa [95% interval] | Reference says yes | Judge says yes |
|---|---|---|---|---|
| faithful | 0.80 | 0.56 [0.33, 0.76] | 0.62 | 0.72 |
| correct | 0.98 | 0.95 [0.84, 1.00] | 0.77 | 0.75 |
| citations_ok | 0.70 | 0.42 [0.23, 0.61] | 0.47 | 0.73 |

## What the numbers say

- **Correct** is judged reliably. It agrees with the reference on 59 of 60 test answers.
- **Faithful** and **citations_ok** are moderate. The pattern is the same on dev and test: the judge says yes where the reference says no (9 and 17 of 60 on test), and almost never the reverse (3 and 1). The judge is too lenient, most on citations. On faithful the leniency is mostly code the passages do not show, which is the strictness question the owner has not yet settled; on citations it misses markers that point at a passage that does not support the sentence.
- **What this does not show:** whether the judge matches a person. Judge and reference are both Google models given the same prompt, which inflates agreement, and the reference itself agrees with Claude's drafts at kappa 0.80, 0.91 and 0.35 on the three metrics, so the citations rule is read differently even between models.

## What is still needed

1. The owner's hand labels on a sample (the blind third first, labelled before opening any model labels), then agreement against those.
2. The bias tests: swapping passage order, padding answers with filler, and a self-preference check.
3. A decision on the code rule for faithfulness, and a prompt revision after hand labels exist. Prompt changes wait for human labels, so nothing is tuned against LLM labels.

Raw files: `evals/judge/v0/judge-dev-*.json`, `judge-test-gemini-3.1-flash-lite.json`, `gemma-labels-*.json`.
