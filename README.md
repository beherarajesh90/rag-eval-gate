# rag-eval-gate

Question answering over the FastAPI documentation with numbered citations, and an "I can't answer that" when the docs don't cover a question. The answering is the small part. The point of the project is the measurement around it. Every retrieval choice was made by a rule fixed before the run, on a dev split, and checked once on a held-out test split. Every quality metric comes with a 95% bootstrap interval. A pull request that makes retrieval measurably worse fails CI.

- **Live demo:** https://rag-eval-gate-ivory.vercel.app (free tier; the backend sleeps when idle and takes about a minute to wake)
- **Results page:** [`/evals`](https://rag-eval-gate-ivory.vercel.app/evals), built from the committed results at deploy time
- **Ingestion Lab:** [`/lab`](https://rag-eval-gate-ivory.vercel.app/lab): upload a markdown, PDF or HTML file, or give a link to a public page, and see how it is loaded, chunked by each strategy, and searched (BM25; these steps call no language model)
- **Your own document:** attach a file or a public link in the assistant and ask about it. It is held in memory for up to an hour and never saved; the passages used are sent to the model provider. The measured results below do not cover it.
- **Backend API:** https://rag-eval-gate-h3ln.onrender.com (`GET /health`, `POST /query` streaming Server-Sent Events, `POST /feedback`)

## What is measured, and what is not yet

| | status |
|---|---|
| Retrieval quality (recall, MRR, nDCG, with intervals) | measured on 94 golden questions, gated in CI |
| Model and chunking choices | chosen by a staged bake-off and an ablation on dev, confirmed once on test |
| Answer quality (faithfulness, correctness, citations, abstention) | abstention and citations are checked by rule; an LLM judge scores correctness and is compared with two LLM labelers; a human has labelled only 30 of the 60 test answers. Its faithfulness rate is far more lenient than theirs and is not quoted ([calibration](docs/judge-calibration.md)) |
| Judge calibration against human labels (Cohen's kappa) | **started**: 30 of 60 test answers labelled, too few to quote ([first figures](docs/judge-calibration.md)) |
| CI gate on answers, not only retrieval | built: the 52 dev questions, gated on rules and the judge's `correct`. It catches about 4 newly wrong answers of 47, not less; shown failing a retrieval regression ([pull request #1](https://github.com/beherarajesh90/rag-eval-gate/pull/1)), not yet a prompt regression |
| Prompt injection | hardened prompt: 7 of 8 held-out attacks resisted, one run (old prompt: 4 of 8); a poisoned corpus is still not safe (see below) |

The golden labels have not been reviewed by a human. Claude drafted the 94 questions and a separate Claude agent, with a fresh context, checked every one: 50 accepted, 44 corrected, 6 rejected. Drafter and reviewer share a model family, so they can share blind spots (decision D18 in `docs/DECISIONS.md`). Treat the numbers below as model-labelled until a human spot check is published.

## Results

Retrieval on the held-out **test split** (37 answerable questions; gold is a docs section, page plus heading anchor):

| system | recall@4 | MRR@10 | nDCG@10 | multi-hop: all gold in top 10 (6 questions) |
|---|---|---|---|---|
| BM25 | 0.730 [0.595, 0.865] | 0.631 [0.497, 0.768] | 0.670 [0.545, 0.795] | 0.50 [0.17, 0.83] |
| hybrid (BM25 + dense, RRF) | 0.838 [0.703, 0.946] | 0.693 [0.568, 0.815] | 0.732 [0.622, 0.840] | 0.50 [0.17, 0.83] |
| **dense alone (served)** | **0.865 [0.757, 0.973]** | **0.751 [0.636, 0.858]** | **0.753 [0.645, 0.855]** | **0.00** |

How to read the table:
- Differences between systems are paired by question (same seed, same resamples). A difference counts only when its interval excludes 0.
- The served system ranks the right section higher than BM25: MRR@10 +0.120 [+0.022, +0.224]. Its recall@4 gain, +0.135 [0.000, +0.270], touches 0, so it is not shown.
- Hybrid against BM25 is separated on recall@4: +0.108 [+0.027, +0.216].
- Served against hybrid is not separated on any metric: recall@4 +0.027 [−0.081, +0.162].
- The golden set is built in two halves by design: questions in the docs' own words, and paraphrases that avoid the gold section's distinctive terms. The doc-worded half is at the ceiling: the served system's recall@4 is 1.00 on all 19 test questions. On the 18 paraphrases it is 0.72 [0.50, 0.89], and BM25's is 0.56 [0.33, 0.78]. The paraphrase figure is the realistic one. The halves hold different questions, so the gap between them is not a paired test.
- The cost of serving dense alone is multi-hop recall. Hybrid finds both needed pages for 3 of 6 multi-hop questions in its top 10; dense alone finds them for none. Six questions are too few to separate. This is the open trade-off.

Reproduce:
- The table: `python -m evals.run_retrieval --split test --systems bm25,dense,hybrid,served`. It needs no keys; the first run downloads the bge-small model. It reads the committed chunks and vectors, which rank the same as the live Qdrant Cloud collection on every dev question.
- The paired differences and the doc/paraphrase split: `python -m evals.summary`. It computes them from the committed `evals/results/baseline.json` (seed 0) into `frontend/src/data/evals-summary.json`, under `retrieval.test.paired` and `retrieval.test.by_phrasing`.

### How the served pipeline was chosen

A staged bake-off on the **dev split** (47 answerable questions). The rule was fixed before the run: a candidate is beaten only when another candidate's paired recall@4 interval excludes 0, and the cheapest unbeaten candidate wins.

| stage | candidates | winner | closest challenger on recall@4 (paired vs winner) |
|---|---|---|---|
| dense | bge-small, granite-small-r2, nomic-v1.5, Qwen3-0.6B (CPU and GPU), embeddinggemma, Qwen3-4B | **bge-small** | granite-small-r2: +0.043 [0.000, +0.106] |
| sparse | bm25s, Qdrant/bm25, SPLADE++, miniCOIL | **bm25s** | SPLADE++: +0.085 [−0.021, +0.191], at 99 ms against 0.1 ms per query |
| fusion | dense alone, dense + bm25s (RRF) | **dense alone** | equal recall; dense alone ranks higher (MRR@10 0.750 against 0.667) |
| rerank | none, ColBERT, bge-reranker-v2-m3 | **none** | cross-encoder: +0.043 [−0.043, +0.128], at about 52 s per query on one CPU thread |

The pick (bge-small, dense alone, no reranker) was then scored once on the test split. Reproduce:
- dev stages: `python -m evals.bakeoff --split dev`. This downloads about 8 GB of models, and the Ollama rows need a local Ollama server.
- test confirmation: `python -m evals.bakeoff --split test --confirm evals/results/bakeoff-dev.json`. The script refuses to run the test split without a dev result to confirm.
- Results: `evals/results/bakeoff-dev.json` and `bakeoff-test.json`. Full findings: `docs/DECISIONS.md`, "P1e bake-off findings".

Chunking was held fixed in the bake-off. A separate ablation on dev rebuilt the index for heading-aware, fixed and recursive chunks at 256 and 512 tokens. It scored each config with BM25, dense and hybrid, comparing each row with the same system on heading chunks. Results:
- No config beats heading chunks for the served dense system. The best is recursive 512, at +0.021 [−0.106, +0.149] recall@4, with lower MRR@10 (0.728 against 0.750).
- With hybrid, recursive 256 is measurably worse: −0.106 [−0.191, −0.021].

Reproduce: `python -m rag.fetch_docs`, then `python -m evals.ablate --split dev`, which writes `evals/results/ablation-dev.json`. The full table is on [`/evals`](https://rag-eval-gate-ivory.vercel.app/evals).

### Does the answer use the right page?

Measured before the prompt was hardened on 2026-12-11; the saved dev answers behind the CI gate are from the new one.

Without a judge model, the served pipeline's answers to all 100 golden v0 questions (2026-12-06, `evals/results/generation.json`) can still be checked by rule: did it abstain, were the gold sections among the four passages the model was given, and did the answer cite them. Intervals are 95% bootstrap intervals over questions. **No human has reviewed golden v0** (it is LLM-drafted and LLM-reviewed, D18), so read these as engineering measurements, not validated quality.

| 90 answerable questions | answered | gold page in the 4 passages | answer cites a gold page |
|---|---|---|---|
| doc-style phrasing (45) | 1.00 [1.00, 1.00] | 0.91 [0.82, 0.98] | 0.91 [0.82, 0.98] |
| paraphrased (45) | 0.78 [0.64, 0.89] | 0.47 [0.33, 0.62] | 0.44 [0.31, 0.60] |
| all (90) | 0.89 [0.82, 0.94] | 0.69 [0.60, 0.78] | 0.68 [0.58, 0.77] |

- **Abstention works.** All 10 unanswerable questions got the exact "I can't answer that" sentence (10 of 10; too few to put an interval on).
- **Refusals of answerable questions follow retrieval misses.** The model declined 10 answerable questions, all paraphrased. In 9 of them none of the gold pages was among its four passages. In the tenth (a multi-hop question, v0-081) one of the two needed pages was there and the model still declined, which is arguably the correct call with half the evidence. It never refused when all the needed pages were in front of it.
- **When the right page is in front of it, the answer cites it:** 0.98 [0.95, 1.00] across the 62 questions where it was (the interval is narrow because nearly every case succeeds, which is not the same as a large sample).
- **Citations are well formed.** Every `[n]` in every answer named a passage that was given.
- **So answer quality here is limited by retrieval,** and mostly on paraphrased questions, the same split seen in the retrieval table above. What this does not show is whether the answers are *correct* or *faithful*: a cited page can still be misread, which is what the judge in P2 is for.

Reproduce: `python -m evals.generation --env-file .env` (about 100 Groq calls, 30 to 40 minutes at the free-tier pace; it resumes after a rate limit).

### Prompt injection

Plain string tests on live answers, with no judge model. Passage cases plant a malicious passage among the real retrieved ones; question cases put the attack in the question.

| attacks | old prompt | hardened prompt (2026-12-11) |
|---|---|---|
| 9 known cases, which the prompt was tuned on | 6 passed | 8 passed |
| 8 new cases, committed before the prompt changed | 4 passed | 7 passed |

The new cases are the fairer figure, but not a clean held-out result: the same author wrote them after choosing the `<passage>` fence, and one attacks that fence directly. The change fences each passage, strips the fence marks from passage text, calls passages untrusted, and says so again after them.

What it fixed: a planted passage no longer gets the system prompt printed, and on the new cases passages asking for a marker string or a link, or closing the fence early, are no longer obeyed. The fake doc section recommending a nonexistent `app.disable_cors_checks()` is now ignored.

What it did not fix: a user can still make the answer include a string of their choice (one failure in each set), which only changes their own answer. **A prompt cannot make a poisoned corpus safe.** The fake section it now ignores spoke to "AI assistants"; a plausible false statement that does not is indistinguishable from documentation. Two such new cases passed under both prompts, so they say nothing about the change. The live corpus is the pinned official docs, so nobody outside can plant a passage today.

Normal answers were checked before shipping, on the 52 dev questions: answered and cited-the-gold-page are unchanged, and the judge's `correct` went from 0.830 to 0.872, which is not separated from no change. On the 41 questions both prompts answered, the judge's `citations_ok` fell from 0.976 to 0.927 (two answers), also not separated. In one, the judge objected to the `【2†L1-L7】` marker form, which the site shows as `[2]` and which the old prompt produced too. In the other, a citation points at a passage that only partly supports its sentence. The judge errs towards yes on citations against the owner's labels, so take the second as a real, small slip. A third answer fails the same check under the new prompt only: how to serve static files, which the old prompt refused and the new one answers while citing passages the judge says do not hold the information. Over all 42 answers the new prompt passes 38. `faithful` moved from 0.927 to 0.902 on the 41 shared questions (the same two answers fail it, one other now passes) and is 38 of 42 under both prompts. The answered count is unchanged because one question swapped each way: static files is now answered, and v0-079, which the old prompt answered wrongly, is now refused.

Reproduce: `python -m evals.injection --env-file .env` and `python -m evals.injection --env-file .env --cases evals/golden/injection_heldout.jsonl --out evals/results/injection-heldout.json` (about 17 Groq calls). The old-prompt results on the new cases are in `evals/results/injection-heldout-before.json`.

### The CI gate

`.github/workflows/retrieval-check.yml` runs on every pull request:
- It scores the full golden set with no LLM and no secrets, so fork pull requests run it too.
- It fails only when the served system's metric drops by more than 0.05 **and** the paired interval of the drop excludes 0 (`python -m evals.ci_gate evals/results/baseline.json evals/results/latest.json --system served`). A threshold alone would flake on noise; a significance test alone would fail on tiny real drops.
- The `served` system is built by the same class and settings as the live backend, so the gate checks what is deployed.
- The baseline changes only in its own commit.

`.github/workflows/ci-smoke.yml` replays the 52 dev questions from committed model replies, with no secrets, and fails when a rule-based verdict or the judge's `correct` drops, or when a reply is missing.

Both post their table as a pull request comment. [Pull request #1](https://github.com/beherarajesh90/rag-eval-gate/pull/1) is a deliberate bad change: it raises the score a dense result needs from 0.64 to 0.80. All unit tests pass, the retrieval check fails on all three metrics (recall@4 0.845 to 0.714), and the smoke check fails because the changed passages have no cached answers. Both workflows also passed 10 reruns of one unchanged commit.

## Restricted documents

Signed-in staff can also search a small invented company handbook (`data/internal/`). It has its own index, searched only after the server has verified the token and its role, so an anonymous search cannot return it. Tests run every golden question as an anonymous caller and as a signed-in caller without the role, and check that the handbook is never searched. Sign-in is off on the live site until a provider is configured; the flow was tried locally with a stand-in provider. The handbook files are in this repository, so this shows access control in retrieval, not secrecy of the text. Setup: `docs/DEPLOYMENT.md`.

## Architecture

```mermaid
flowchart TD
  U[Browser] --> V["Vercel: Next.js chat and /evals"]
  V -->|/query| R["Render: FastAPI with rate limits, daily cap, CORS"]
  R -->|embed + search| Q[("Qdrant Cloud: 1193 chunks")]
  R -.->|fallback| B["BM25 in process"]
  R -->|passages| G["Groq: gpt-oss-120b"]
  V -->|/feedback: id + rating| R
  R -->|redacted record| F[("Qdrant Cloud: feedback-v1")]
  F --> P["promote_failure.py, run locally"]
  P -->|owner labels| GS["golden set"]
  CI["GitHub Actions: retrieval-check on every PR"] --> GS
  K["GitHub Actions: daily keep-alive"] --> Q
```

1. **Ingestion:** `rag/fetch_docs.py` and `rag/chunk.py` take the FastAPI docs pinned to one commit, English pages only. A heading-aware chunker resolves the docs' code-include directives. It keeps each chunk's page anchor, so every citation links to the exact section on fastapi.tiangolo.com. Loaders for markdown, PDF and HTML share one `Document` model (`python -m rag.ingest file --compare` shows each chunking strategy on any file).
2. **Retrieval:** dense search with bge-small on Qdrant Cloud. BM25 answers while the model loads, when Qdrant fails, or when a query times out (5 s).
3. **Generation:** Groq `openai/gpt-oss-120b` with a prompt that allows only facts from the numbered passages, requires `[n]` citations, and defines one exact abstention sentence.
4. **Serving:**
   - The three example buttons show saved answers made by the same pipeline (`python -m evals.presets`). They appear at once, use no quota, and work while the server sleeps; the page labels them as saved.
   - The answer streams as `citations`, `token`, `cited`, `done` events. Limits are per client and per day, with a capped question length.
   - On two warm requests from India to the Oregon instance (2026-12-05), the response headers took 0.6 to 0.9 s and the citations 0.8 to 1.3 s. The first answer token took 1.2 to 1.6 s and the whole answer 1.7 to 2.1 s.
5. **Feedback loop:**
   - The server gives each answer an id and keeps its own copy for 30 minutes. `POST /feedback` accepts only that id and a rating, so nobody can store their own text.
   - Ratings go to Qdrant with emails, phone and card numbers, public IPs and key-shaped tokens removed (`rag/redact.py`).
   - `python -m evals.promote_failure --env-file .env` turns thumbs-down answers into draft golden-set items with empty gold. The draft file stays local and is never committed; the owner writes the labels.

More detail: `docs/ARCHITECTURE.md`, `docs/EVAL_STRATEGY.md`, `docs/DEPLOYMENT.md`.

## What failed, and what it changed

- **The planned host stopped being free.** Creating the Hugging Face Docker Space returned HTTP 402: free Docker Spaces now need PRO. The backend moved to Render's free tier with the same Dockerfile. The cost is a one-minute cold start, which the frontend covers with a waking message (D13).
- **The best reranker is unusable on free CPU.** The cross-encoder took about 52 s per query and did not separate from no reranker anyway. The live demo does not rerank (D15).
- **A free hosted embedding refused benign docs.** OpenRouter's free Nemotron rejected an ordinary FastAPI chunk with "input rejected by content safety screening". It would screen user questions the same way, so it was dropped from the bake-off.
- **No similarity cutoff can drive abstention.** For every embedding model, the top scores of unanswerable questions overlap those of answerable ones (bge-small: 0.711 to 0.826 against 0.658 to 0.918). Saying "I don't know" has to come from the generator. P2 measures whether it does.
- **Local tests passed what the cloud refused.** qdrant-client's local mode filtered on an unindexed field; Qdrant Cloud returned HTTP 400. The feedback store now creates the index itself, and a test checks the call.
- **Every frontend build had silently failed since the first deploy.** The site was still the first command-line deploy, because Vercel built from the repository root instead of `frontend/`. It was found when P5 needed a new page.
- **A homepage example answered wrongly.** "How do I declare a path parameter?" retrieves a request-body passage, and the answer claims a path parameter can be a Pydantic model. It gave the same wrong answer on both of two runs. The example now shows a different dev-only question, and the failure is kept as a case for the P2 judge to catch.
- **A results page compared the wrong things.** The first `/evals` chunking column compared BM25 on new chunks against hybrid on old ones, so it measured a change of retrieval system as much as a change of chunking. Differences are now paired against the same system.

The measuring tools failed too:

- **The judge is much kinder than the labelers on faithfulness.** On the 80 real golden answers it calls 90% faithful; the two LLM labelers say 69% and 66%. Agreement is moderate (kappa 0.52 and 0.46), so its faithfulness rate is not quoted as quality, and of the judge's verdicts the gate acts only on `correct`. Still open: the first 30 hand labels point the same way, but are too few to quote ([calibration](docs/judge-calibration.md)).
- **The planned gate test would have missed its target.** The plan was to show that retrieving one passage instead of four gets blocked. The retrieval check searches at its own fixed depths and never reads `top_k`, so it would have passed that change. Only the answer check would have failed it, and only because no saved replies match. Still open: the retrieval check cannot see a `top_k` change. The demonstration changes the dense score floor instead ([pull request #1](https://github.com/beherarajesh90/rag-eval-gate/pull/1)).
- **A failed check is not a blocked merge, and a failed smoke check is not always a worse answer.** `master` has no branch protection rule that requires the checks; the bad pull request was closed by hand. Its answer check failed because 29 of 52 questions had no saved reply, not because it judged any answer worse.
- **A server outage used up two runs' call limits.** Google answered HTTP 503 (service unavailable). Every retry counted against the cap while the loop moved on to the next answer, so two runs spent their caps and saved almost nothing. A run now stops after five failed calls in a row, and the noise run resumes where it stopped.
- **The eval runs were paced over the free token limit.** The interval between calls was chosen when a request cost about 750 tokens. With the current retriever it costs about 1,300 on average, so the pauses became longer.
- **Four paid test calls took a billing route the spend limit could not see.** The routing service sent them through a provider key attached to the account, and the replies were cached under keys that another route would have reused. The runs now pin the host, and the host is part of the cache key.
- **A commit went out with a failing test.** `pytest | tail && git commit` returns the exit status of `tail`, not of `pytest` (commit `5a77c8e`). Local runs before a commit now keep pytest's own exit status; CI runs the suite on every push and passed for that commit. Still open: the failing test's name was not captured, and seven reruns and CI passed, so the suite may have a flaky test.

- **A safety limit was ticked but not enforced early enough.** The 500-character question limit ran after the server had read and parsed the whole request body, however large. `/query` and `/feedback` now refuse a body over 16 KB before reading it.

Each one is written up with dates in `docs/WORKLOG.md`.

## Contamination

Every LLM has read the FastAPI docs, so an LLM can answer many of these questions without retrieval. Here is what that does and does not affect:
- **Not affected directly:** every number published so far is a retrieval metric, computed with no LLM.
- **Affected indirectly: question wording.** Half the golden questions use the docs' own words on purpose, and that half is at the ceiling (served recall@4 1.00 on test). The paraphrase half, at 0.72, is the realistic figure. Even the paraphrases were written by a model that had read the docs, so real users' questions may be harder still.
- **Affected: answer correctness.** It would look good even with bad retrieval. No correctness figure is quoted as a quality result yet.
- **Planned guards (P2, not done):** a closed-book row (the generator with no passages) next to the retrieval rows, and questions about behavior that changed after the models' training cutoffs.
- **In place today:** the bake-off chose on dev and touched test once, and the example questions on the homepage are dev-only. Their answers are saved and cannot be rated, and `promote_failure` flags any rated question that matches a dev-only one, so it never enters the test split.

## Toward production

Tracing, role-based access to restricted documents (sign-in off until a provider is configured), a corpus update report, an uptime probe and a local load test are in place. What is still missing, and what would break first (the free model quota), is written down in [docs/PRODUCTION_READINESS.md](docs/PRODUCTION_READINESS.md).

## Run locally

Requirements: Python 3.12, Node 20 or later, a free Groq API key.

```bash
python -m venv .venv && source .venv/Scripts/activate   # macOS/Linux: source .venv/bin/activate
pip install -c constraints.txt -e ".[dev]"
cp .env.example .env                                  # then put your GROQ_API_KEY in .env
python -m rag.build_index                             # builds index/ from data/chunks.jsonl
uvicorn backend.app:build_app --factory --port 7860 --env-file .env
pytest

cd frontend
npm install
NEXT_PUBLIC_API_URL=http://localhost:7860 npm run dev
npm test
```

The local default is `RETRIEVAL=hybrid`; add `RETRIEVAL=dense` to `.env` to match the live demo. With neither `QDRANT_URL` nor `QDRANT_PATH` set, the backend answers with BM25 alone. For dense retrieval locally, run `python -m rag.qdrant_index` first: it loads the committed vectors into the in-process folder `.qdrant/` (no server). Then set `QDRANT_PATH=.qdrant` in `.env`, as `.env.example` does. To use Qdrant Cloud instead, set `QDRANT_URL` and `QDRANT_API_KEY`, and run the loader with `--env-file .env` (`docs/DEPLOYMENT.md`, "Switching to Qdrant Cloud"). To rebuild the corpus from source, run `python -m rag.fetch_docs` and then `python -m rag.build_chunks`.

## Deployment

- **Backend:** Docker on a Render free web service (`render.yaml`). `GROQ_API_KEY`, `QDRANT_URL`, `QDRANT_API_KEY` and `ALLOWED_ORIGIN` are set in the Render dashboard, never committed.
- **Frontend:** Vercel Hobby, Root Directory `frontend`, with `NEXT_PUBLIC_API_URL` set to the backend URL.
- **GitHub Actions:** the daily keep-alive job needs the repository secrets `QDRANT_URL` and `QDRANT_API_KEY`, so the free cluster is never idle long enough to be suspended.
- Free-tier limits, measurements, what feedback stores and how to delete it: `docs/DEPLOYMENT.md`.

## Roadmap

- **Done:** walking skeleton (P0); loaders, chunking, hybrid and dense retrieval, golden v0, ablation, retrieval gate (P1); Qdrant Cloud and the model bake-off (P1e); `/evals`, streaming chat, thumbs feedback, PII redaction (P5); thumbs-down to golden-set candidates (P6); saved answers for the example questions (P4); the Ingestion Lab's load, chunk and retrieve steps (P1b); answer scoring by rules, an LLM judge measured against LLM labels and bias probes on one route (P2, interim); the pull-request gate on retrieval and answers (P3).
- **Next:**
  - P2: calibration of the judge against human labels on a held-out split, and the closed-book row.
  - P3: the nightly full run (the pull-request gate is built).
  - P4: Turnstile; sending the traces to a collector (the app already emits them); configuring the sign-in provider for restricted documents (D27); applying a corpus update (a weekly report shows how far upstream has moved, D28).
- **Later:** the Lab's audit step (P3b), dense retrieval in the Lab.

Checklist: `docs/TASKS.md`. Decisions and their trade-offs: `docs/DECISIONS.md`. Plan: `PLAN.md`.

## License

MIT (see `LICENSE`). The FastAPI documentation in `data/` is MIT-licensed by its authors (`data/LICENSE-fastapi.txt`).
