# Judge calibration (interim: mostly measured against LLM labels; first 30 human labels on 2026-12-11)

**Current figures are the rubric v2 ones** (D22: `【n】` counts as a citation, and scaffolding code needs no support); see "Rubric v2" below. The sections before it were produced under rubric v1 and are kept as the record of how the judge was chosen. `gemini-3.1-flash-lite` stays the judge; the evidence for picking it over 3.5 is from v1.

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

`gemini-3.1-flash-lite` has the higher kappa on every metric, so it is the judge. Both models judged the same 62 answers, so the comparison is paired (D17): the kappa difference, resampling the same answers for both models, is +0.29 [+0.10, +0.48] on faithful and +0.20 [+0.02, +0.41] on citations_ok, which excludes zero, and +0.18 [−0.13, +0.50] on correct, which does not. The 3.5 model also needed 6 retries on 62 calls and the 3.1 model none. The 3.1 model returned a verdict that contradicted its own evidence list on 2 dev answers and 1 test answer; those are included in the agreement figures.

## Test: the chosen judge, run once

| Metric | Agreement | Kappa [95% interval] | Reference says yes | Judge says yes |
|---|---|---|---|---|
| faithful | 0.80 | 0.56 [0.33, 0.76] | 0.62 | 0.72 |
| correct | 0.98 | 0.95 [0.84, 1.00] | 0.77 | 0.75 |
| citations_ok | 0.70 | 0.42 [0.23, 0.61] | 0.47 | 0.73 |

## What the numbers say

- **Correct** is judged reliably. It agrees with the reference on 59 of 60 test answers.
- **Faithful** and **citations_ok** are moderate. The pattern is the same on dev and test: the judge says yes where the reference says no (9 and 17 of 60 on test), and almost never the reverse (3 and 1). The judge is too lenient.
- **Why the judge is lenient on faithful** (read from the 9 test cases where the judge said yes and the reference said no): 8 of the 9 answers contain code, but the reference's stated reason is about code in only 3 of them (j-v0-018, 048 and 062). The other 6 are claims in the prose that the passages do not state, for example a "FastAPI Cloud deployment" command in the VS Code extension (j-v0-089). So the leniency is not mainly about code; the judge also lets unsupported prose claims through.
- **Why the judge is lenient on citations_ok** (the 17 test cases): 7 are the reference penalising the fullwidth `【2】` marker form that gpt-oss writes, which the judge accepts; 3 are about marker placement (a single marker at the end of the answer, or none in the prose); 7 are a marker attached to a sentence its passage does not support. The app itself accepts `【n】` as a citation, so whether that format counts as a fault is a rule the owner has not decided. A clear rule would likely raise the agreement on citations_ok more than any prompt change.
- **Without any labels:** on the answers built to be wrong by rule, the judge rejected 9 of the 12 with moved citations (citations_ok false) and all 10 answers paired with another question's answer (correct false), across dev and test. Gemma caught 11 of 12 and 10 of 10. A moved citation can occasionally land on a passage that still supports the sentence, so 9 of 12 is not always three judge errors.
- **What this does not show:** whether the judge matches a person. Judge and reference are both Google models given the same prompt, which inflates agreement, and the reference itself agrees with Claude's drafts at kappa 0.80, 0.91 and 0.35 on the three metrics, so the citations rule is read differently even between models.

## Bias probes: does the verdict change when it should not?

Run on `gemini-3.1-flash-lite` over all 122 answers, with no reference labels: each probe changes an answer in a way that should not change any verdict, and the figure is how often the judge's verdict differs from its own verdict on the unchanged answer (`evals/judge/bias.py`, results in `evals/judge/v0/bias-gemini-3.1-flash-lite.json`).

| Probe | faithful flips | correct flips | citations_ok flips |
|---|---|---|---|
| Passages listed in reverse order, citations renumbered to match | 8 of 122 (4 yes to no, 4 no to yes) | 5 (4 yes to no, 1 no to yes) | 10 (6 yes to no, 4 no to yes) |
| A claim-free paragraph appended to the answer | 7 (4 yes to no, 3 no to yes) | 0 | 9 (6 yes to no, 3 no to yes) |

- **Rates:** 4% to 8% of verdicts flip under a reorder, and 0% to 7% under padding. The first run of the reorder probe missed the `【1†L1-L9】` marker form (7 of the 122 answers use it), which left those citations pointing at the wrong passage after the swap; that is fixed and rerun, and one verdict changed because of it. The 12 answers whose citations were moved by rule (the basis of the "9 of 12" figure above) contain no `†` markers, so they are fully moved. Correct is the steadiest, with no flips at all under padding.
- **Direction:** a judge that preferred longer answers would say yes more often after padding. It does not: of the 16 padding flips, 10 go yes to no and 6 go no to yes, so padding does not buy a better verdict. The 23 reorder flips lean slightly the same way (14 yes to no, 9 no to yes), which at this size is a hint, not a finding.
- **What is missing:** the judge's own run-to-run noise. Gemini at temperature 0 is not guaranteed to return identical replies, so some of these flips may be noise and not bias. A rerun of the unchanged prompt without the cache would give that floor; it needs about 122 calls and waits for the daily limit on this model to reset.
- **Not run:** self-preference, which needs answers written by a Gemini generator.

## Rubric v2: the rule for reading the second reference, written before the numbers

DeepSeek V4.1 Flash labels the same 122 answers as a second, non-Google reference (D23). The question is whether the judge's agreement with Gemma is inflated by their shared family. The rule, fixed in advance (2026-12-10):

- Inflation is reported only if kappa(judge, Gemma) minus kappa(judge, DeepSeek), paired over the same answers, has a 95% interval that excludes zero on a metric, **and** DeepSeek does at least as well as Gemma on the answers built to be wrong by rule. Otherwise a weaker labeler would look like inflation.
- Anything else is reported as no evidence of inflation, which is not the same as evidence of none.
- Claude's drafts are left out of every v2 agreement figure, because they follow the v1 code rule.

## Rubric v2: the two labelers (done; the judge's v2 run is not)

**What the rule change moved** (Gemma's labels, v1 against v2, all 122 answers): citations_ok changed on 27 answers, 25 from no to yes (21 of them use `【】`) and 2 from yes to no, taking the yes-rate from 0.56 to 0.75. faithful changed on 2 answers and correct on 1, all from no to yes. So almost all of the change is the citation form; the scaffolding rule barely moved Gemma's faithfulness labels.

**How far two labelers agree** (Gemma 4 31B against DeepSeek V4.1 Flash, both under v2, all 122 answers). This is the ceiling to read any judge figure against, not a measure of correctness.

| Metric | Agreement | Kappa [95% interval] | DeepSeek says yes | Gemma says yes |
|---|---|---|---|---|
| faithful | 0.91 | 0.82 [0.70, 0.92] | 0.54 | 0.60 |
| correct | 0.94 | 0.84 [0.72, 0.94] | 0.75 | 0.79 |
| citations_ok | 0.79 | 0.52 [0.36, 0.66] | 0.61 | 0.75 |

On the answers built to be wrong by rule, DeepSeek caught 12 of 12 moved citations and 10 of 10 swapped answers; Gemma caught 10 of 12 and 10 of 10. Citations_ok stays the weak metric even between two labelers under the clarified rule. `evals/judge/v0/disagreements.json` now lists the 21 non-blind answers the two labelers disagree on.

**Amendment to the reading rule** (2026-12-10, made after the two labelers' numbers were known and before any v2 judge number existed):

- Every judge-against-reference kappa is shown with both yes-rates. DeepSeek says yes to citations_ok less often than Gemma (0.61 against 0.75), so a lenient judge can score a higher kappa against Gemma only because their yes-rates line up. If a gap appears on a metric where the judge's yes-rate is closer to Gemma's than to DeepSeek's, it is reported as "consistent with shared family or shared leniency; the two cannot be separated", not as inflation.
- All three models got the same prompt, so the comparison is about model family, not about the prompt.
- The comparison uses all 122 answers, because nothing is chosen from it. The test split alone is reported as a secondary figure.

## Rubric v2: the judge (all 122 answers)

The judge against each labeler. The last two answers (both built to be wrong) were judged after the daily limit reset; the figures moved by 0.02 at most from the 120-answer table.

| Metric | vs Gemma: kappa [95%] | vs DeepSeek: kappa [95%] | Gap (Gemma minus DeepSeek), paired | Yes-rates: judge / Gemma / DeepSeek |
|---|---|---|---|---|
| faithful | 0.52 [0.36, 0.67] | 0.46 [0.31, 0.61] | +0.06 [−0.03, +0.15] | 0.72 / 0.60 / 0.54 |
| correct | 0.86 [0.73, 0.95] | 0.80 [0.66, 0.92] | +0.06 [−0.06, +0.18] | 0.77 / 0.79 / 0.75 |
| citations_ok | 0.61 [0.42, 0.77] | 0.38 [0.22, 0.54] | +0.23 [+0.09, +0.36] | 0.83 / 0.75 / 0.61 |

Read by the rule fixed above:

- **citations_ok:** the judge agrees with Gemma more than with DeepSeek, and the gap excludes zero. The judge's yes-rate also sits closer to Gemma's, so this is **consistent with shared family or shared leniency; the two cannot be separated**. It is not reported as proven inflation. The rule's second condition, that DeepSeek does at least as well as Gemma on the answers built to be wrong, was met (12 of 12 and 10 of 10 against 10 of 12 and 10 of 10), so the whole rule has been applied.
- **faithful and correct:** no evidence of inflation. (On the test split alone faithful does show a gap, +0.14 [+0.03, +0.27]; it is a secondary figure with the same yes-rate caveat.)

**Without any labels:** the judge rejected 9 of the 12 moved citations and 10 of 10 swapped answers (DeepSeek 12 and 10, Gemma 10 and 10).

**What this means for the 80 real answers.** These are the answered golden questions, so the judge's yes-rates on them are what a headline number would show: faithful 0.90, correct 0.91, citations_ok 0.98. The labelers say faithful 0.69 and 0.66, correct 0.93 and 0.88, citations_ok 0.90 and 0.75. The judge is close on correct and **much too lenient on faithful**: it would overstate faithfulness by more than 20 points against either labeler. Until hand labels say who is right, the judge's absolute faithful and citations_ok rates must not be published as quality figures; its use is catching changes between runs, and correct is the metric it can carry.

**How much of a real regression the judge would see.** Of the answers a labeler marks "no", the share the judge also marks "no":

| Metric | where Gemma says no | where DeepSeek says no |
|---|---|---|
| faithful | 28 of 49 (57%) | 29 of 56 (52%) |
| correct | 24 of 26 (92%) | 25 of 31 (81%) |
| citations_ok | 18 of 31 (58%) | 18 of 47 (38%) |

So if faithfulness got worse, the judge would show only about half of it. A CI gate that uses faithful or citations_ok has to set its thresholds with that in mind; correct is the metric the judge can carry.

**Rule for reading the bias probes against noise** (2026-12-10, written before any noise figure exists). For each metric and probe, every answer gets two yes/no indicators: did the verdict differ under the probe, and did it differ on a plain rerun of the unchanged prompt, both against the same baseline. A probe counts as a bias only if the paired bootstrap interval, over answers, on the difference between the two flip rates excludes zero. Otherwise it is reported as "not distinguishable from run-to-run noise". With 5 to 10 flips in 122 this will rarely separate, so a null result is the expected outcome. Reading the v1 probe figures against a v2 noise figure would compare across rubric versions and is labelled as such.

**Rule for treating the two routes as the same judge** (2026-12-10, written before the OpenRouter runs). The same model can be called on the owner's free AI Studio key or, paid, through OpenRouter on Google Vertex. They count as interchangeable for CI only if, on each metric, the rate at which the Vertex baseline differs from the AI Studio verdicts is not distinguishable (paired bootstrap, 95%) from the rate at which Vertex differs from its own plain rerun. The comparison costs no extra calls.

## Rubric v2: noise, bias and the two routes (through OpenRouter on Vertex)

All on `google/gemini-3.1-flash-lite` pinned to Vertex, over all 122 answers, against a baseline made on the same route (files tagged `or-`). The same figures from the free AI Studio route were not obtained: the owner deferred them on 2026-12-10 after Google returned HTTP 503 on the first attempt. By the replication rule below, anything found here stands as a result on one route only.

| Metric | Plain rerun (noise) | Passages reversed | Claim-free paragraph added | Vertex against AI Studio |
|---|---|---|---|---|
| faithful | 2 of 122 | 9 (7 yes to no) | 8 (4 yes to no) | 6 |
| correct | 2 | 5 (2 yes to no) | 2 (0 yes to no) | 2 |
| citations_ok | 2 | 8 (6 yes to no) | 10 (6 yes to no) | 4 |

Read by the rules written before these runs (difference in flip rate against the plain rerun, paired bootstrap, 95%):

- **Reordering the passages is a bias on faithful by the rule (95%, uncorrected), with a thin margin:** +0.06, interval just above zero. The flips lean towards "no" (7 of 9), so where a passage sits changes how strictly the judge reads support. Not separated on correct or citations_ok (the citations_ok interval touches zero).
- **Padding is a bias on citations_ok by the rule (95%, uncorrected), with a thin margin:** +0.07, interval just above zero. On faithful it is **undetermined**: see below. Not on correct.
- **The two routes** are not distinguishable from Vertex's own noise on any metric, so by the rule they count as interchangeable for CI. This rests on 2 to 6 flips per metric.
- **Noise itself is small:** about 2% of verdicts change on a plain rerun.

**How the intervals were computed here.** The noise run saved which answers flipped (4 of them) but not on which metric, and its replies are not cached, so each metric's interval was computed for all 6 ways of assigning 2 flips to those 4 answers. The conclusions above hold under every assignment except padding on faithful, which holds under 3 of 6 and is therefore reported as undetermined. The runners now save every verdict. Six comparisons were made and the noise floor was measured once. **Corrected for the six comparisons** (99.2% intervals), neither result above survives: no probe separates from noise on any metric (padding on citations_ok does under 1 of the 6 assignments only). So these are hints of position and padding sensitivity, not established biases. The rule itself is `read_bias` in `evals/judge/analyze.py`.

**Replication rule** (2026-12-10, written before any AI Studio noise or probe figure exists): a probe counts as a robust bias on a metric only if it separates from noise at 95% on both routes. A result found on one route only is reported as that.

## First human labels (2026-12-11, 30 of 60 test answers)

The owner labelled 30 test answers by hand with drafts hidden, in two sittings: all 19 blind ones and 11 more. 15 are real answers and 15 were built to be wrong. This is too few to quote as a calibration. It is one labeller, passages were shown cut at 500 characters unless opened in full, and, as for every v2 test figure, this is not a clean held-out result. No model was called: `python -m evals.judge.owner_report --out evals/judge/v0/owner-v2-test.json`.

Agreement with the owner on all 30 (raw agreement; kappa with 95% bootstrap interval):

| Metric | Judge | Gemma | DeepSeek |
|---|---|---|---|
| faithful | 0.83; 0.66 [0.38, 0.90] | 0.70; 0.39 [0.03, 0.67] | 0.70; 0.40 [0.05, 0.73] |
| correct | 0.83; 0.51 [0.05, 0.84] | 0.83; 0.51 [0.05, 0.84] | 0.87; 0.63 [0.21, 0.92] |
| citations_ok | 0.67; 0.35 [0.07, 0.64] | 0.67; 0.35 [0.07, 0.65] | 0.57; 0.13 [−0.22, 0.47] |

The built negatives lift these. On the 15 real answers alone, as counts of "yes" and of answers where the model agreed with the owner:

| Metric | Owner says yes | Judge | Gemma | DeepSeek |
|---|---|---|---|---|
| faithful | 10 | 13 yes, agrees on 12 | 11 yes, agrees on 10 | 9 yes, agrees on 10 |
| correct | 14 | 14 yes, agrees on 13 | 14 yes, agrees on 13 | 13 yes, agrees on 14 |
| citations_ok | 10 | 14 yes, agrees on 9 | 14 yes, agrees on 9 | 9 yes, agrees on 8 |

- **faithful:** on real answers the judge says yes more often than the owner, and all three of their disagreements go that way. The owner's rate falls between the two labelers'. This points the same way as the earlier finding that the judge is lenient. The first 20 labels had pointed the other way (judge and owner agreed on all 9 real answers), which did not hold with six more. Two things could cause that, and these labels cannot separate them: figures this small move, and the standard may have changed. Between the sittings the owner was told that two of their `correct` labels looked wrong and was advised to check the reference sections before saying yes. In the first sitting the owner said yes to 8 (faithful), 9 (correct) and 7 (citations_ok) of 9 real answers; in the second, to 2, 5 and 3 of 6, where the judge said yes to 5, 6 and 6.
- **correct:** only one real answer is marked wrong by the owner, so kappa on real answers says nothing. Over all 30, two answers that the judge, Gemma and DeepSeek all reject were accepted by the owner. On Claude's reading of both (not a human check) the models are right. One is a swapped answer about a different subject from its question, and one is a real answer that names a different mechanism from the reference section. The labels are left as recorded, since they can no longer be redone blind. The judge also disagrees the other way on three answers, which it accepted and the owner rejected: the one real answer the owner marked wrong (Gemma accepted it too, DeepSeek did not) and two built to be wrong. That is the direction a CI gate cares about. Those three were not read, so only the cases that favour the models were examined.
- **citations_ok:** the weakest metric, and the clearest gap: the judge accepts 14 of the 15 real answers and the owner 10.
- **A check on the labels:** of the built negatives in this sample, the owner marked "no" on the targeted metric for 2 of 2 changed facts (faithful and correct), 4 of 5 added unsupported sentences (faithful), 4 of 5 moved citations (citations_ok) and 2 of 3 swapped answers (correct).
- **Against Claude's drafts** on the 19 blind answers (drafts written under the older code rule): faithful agrees on 95%, correct on 89%, citations_ok on 63%.

## What is still needed

1. More hand labels from the owner: the other 30 test answers, then dev. Label the blind third in the labelling tool before opening any file in `evals/judge/v0/` (the drafts, Gemma's labels and the judge result files all carry verdicts for the blind answers), so that sample stays unanchored. Test split first: `python -m evals.judge.label evals/judge/v0/examples.jsonl --split test --no-drafts`. Then `python -m evals.judge.owner_report` compares the owner's labels with the judge's and both labelers' committed verdicts, with no model call and without writing to the examples. It works on a partly labelled split.
2. A self-preference check. (The noise floor was measured on the Vertex route; see above.)
3. Deferred by the owner on 2026-12-10: the same noise and bias figures on the free AI Studio route. The first attempt failed on HTTP 503 (service unavailable) from Google before it produced a figure. The code rule and the `【n】` question are decided (D22). The test split has now informed a rule change (the `【n】` question came to light by reading its errors), so v2 test figures are not a clean held-out result and must say so. Any prompt revision beyond the rules waits for hand labels. Prompt changes wait for human labels, so nothing is tuned against LLM labels.

Raw files: `evals/judge/v0/judge-dev-*.json`, `judge-test-gemini-3.1-flash-lite.json`, `bias-gemini-3.1-flash-lite.json`, `gemma-labels-*.json`, `owner-v2-test.json`.
