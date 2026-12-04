# rag-eval-gate

Retrieval-augmented question answering over the FastAPI documentation, with numbered citations and an honest "I can't answer that" when the docs don't cover a question. The goal of the project is the evaluation around it: a human-calibrated LLM judge and a CI gate that blocks quality regressions. Those arrive in later phases (see Roadmap).

- **Live demo:** https://rag-eval-gate-ivory.vercel.app
- **Backend API:** https://rag-eval-gate-h3ln.onrender.com (`GET /health`, `POST /query`). The free instance sleeps when idle; the first request can take about a minute.

## Status

P0, the walking skeleton, is deployed end to end on free tiers: FastAPI docs only, one LLM call per question, streamed answers with citations. P1 added loaders, chunking strategies and hybrid retrieval (BM25 plus dense, live). P1d added a golden question set, retrieval metrics with confidence intervals, a chunking ablation, and a retrieval check on every pull request. P1e added a Qdrant backend (in-process for tests and CI) and a staged embedding bake-off across CPU, GPU and hosted models.

## Results

Retrieval on **golden v0, 94 reviewed questions** (84 answerable: 70 single-hop, 14 multi-hop; 10 unanswerable). Claude drafted the questions in session, and a fresh-context Claude opus agent reviewed every one: 50 accepted unchanged, 44 corrected (27 got extra acceptable sections, 17 a fixed question or gold), 6 rejected. **No human has reviewed these labels yet** (D18). Gold is a docs section (page plus heading anchor); intervals are 95% bootstrap intervals, and differences between systems are paired by question. Details: `docs/EVAL_STRATEGY.md`.

Held-out **test split** (37 answerable questions), as served:

| system | recall@4 | MRR@10 | nDCG@10 | multi-hop: all gold in top 10 (6 questions) |
|---|---|---|---|---|
| BM25 | 0.730 [0.595, 0.865] | 0.631 [0.497, 0.768] | 0.670 [0.545, 0.795] | 0.50 [0.17, 0.83] |
| **dense alone (served since P1e part 3)** | **0.865 [0.757, 0.973]** | **0.751 [0.636, 0.858]** | **0.753 [0.645, 0.855]** | **0.00** |
| hybrid (served until P1e part 3) | 0.838 [0.703, 0.946] | 0.693 [0.568, 0.815] | 0.732 [0.622, 0.840] | 0.50 [0.17, 0.83] |

Hybrid finds more than BM25 (recall@4 +0.108, paired interval [+0.027, +0.216]). Dense alone and hybrid cannot be told apart on recall at this size; on the dev split dense ranks the right section higher (MRR@10 hybrid minus dense −0.083 [−0.155, −0.017]). On test, hybrid found all sections of 3 of 6 multi-hop questions and dense 0 of 6, too few to separate. The P1e bake-off below settles the fusion on dev: dense alone wins by the rule fixed before the run, and the test split confirms no measurable difference.

Chunking ablation, **dev split** (47 answerable questions), each config rebuilt from the raw docs and scored by span overlap:

| config | system | chunks | recall@4 | MRR@10 | recall@4 vs heading/hybrid (paired) |
|---|---|---|---|---|---|
| heading (served) | hybrid | 1193 | 0.830 [0.723, 0.936] | 0.667 [0.559, 0.770] | baseline |
| heading | dense | 1193 | 0.830 [0.723, 0.936] | 0.750 [0.640, 0.858] | +0.000 [−0.085, +0.085] |
| heading | BM25 | 1193 | 0.660 [0.532, 0.787] | 0.567 [0.446, 0.685] | −0.170 [−0.298, −0.064] |
| fixed 256 | hybrid | 1043 | 0.787 [0.681, 0.894] | 0.696 [0.582, 0.807] | −0.043 [−0.106, +0.000] |
| fixed 512 | hybrid | 523 | 0.830 [0.723, 0.936] | 0.716 [0.606, 0.823] | +0.000 [−0.085, +0.085] |
| recursive 256 | hybrid | 1059 | 0.723 [0.596, 0.830] | 0.646 [0.530, 0.754] | −0.106 [−0.191, −0.021] |
| recursive 512 | hybrid | 533 | 0.830 [0.723, 0.936] | 0.753 [0.638, 0.855] | +0.000 [−0.085, +0.085] |

On recall@4, no chunking config beats the served heading chunker, and recursive at 256 is measurably worse. Recursive at 512 ranks better with hybrid (MRR@10 +0.085 [−0.004, +0.179], nDCG@10 +0.071 [−0.007, +0.153]), close to but not yet separated from heading. The P1e bake-off kept heading chunks fixed, so the retest of recursive 512 with dense alone is still open (`docs/TASKS.md`). Three of the four span configs (overlap 32) raise BM25 recall@4 from 0.660 to 0.745 (paired +0.085 [0.000, +0.191]), also not separated. The full table, with dense and BM25 rows for every config, is in `evals/results/ablation-dev.json`.

Model bake-off, **dev split**, chosen with a rule fixed before the run (a candidate is beaten only when a paired interval excludes 0; the cheapest unbeaten one wins). Details and trade-offs: `docs/DECISIONS.md`, "P1e bake-off findings".

| stage | candidates | winner | best other on recall@4 (paired vs winner) |
|---|---|---|---|
| dense | bge-small, granite-small-r2, nomic-v1.5, Qwen3-0.6B (CPU and GPU), embeddinggemma, Qwen3-4B | **bge-small** (served) | granite-small-r2 0.872 vs 0.830, +0.043 [0.000, +0.106] |
| sparse | bm25s, Qdrant/bm25, SPLADE++, miniCOIL | **bm25s** (served) | SPLADE++ 0.745 vs 0.660, +0.085 [−0.021, +0.191] |
| fusion | dense alone, dense + bm25s (RRF) | **dense alone** | equal recall; dense alone ranks higher (MRR@10 0.750 vs 0.667) |
| rerank | none, ColBERT, bge-reranker-v2-m3 | **none** | cross-encoder 0.872 vs 0.830, +0.043 [−0.043, +0.128], about 52 s per query on one CPU thread |

On the held-out test split, run once, the chosen pipeline (dense alone) scores recall@4 0.865 against 0.838 for the served hybrid, a difference of +0.027 [−0.081, +0.162]: not shown better. Hybrid still finds both pages of more multi-hop questions (3 of 6 against 0 of 6 in the top 10). Hosted embedding rows (OpenRouter, OpenAI) were not run, because no key was set. Reproduce: `python -m evals.bakeoff --split dev` (downloads about 8 GB of models; the Ollama rows need a local Ollama server).

These tables are on the live site at [`/evals`](https://rag-eval-gate-ivory.vercel.app/evals), built from `frontend/src/data/evals-summary.json`; after any results change, run `python -m evals.summary` and commit the file (a test fails when it is stale).

Reproduce: `python -m evals.run_retrieval --split test` and `python -m evals.ablate --split dev` (the ablation needs `python -m rag.fetch_docs` first). Every pull request runs `.github/workflows/retrieval-check.yml`: the full golden set, no LLM and no secrets, and it fails only when a metric drops by more than 0.05 and the paired interval of the drop excludes 0 (`python -m evals.ci_gate`). It gates the `served` system, built by the same class and settings as the live backend; CI has no Qdrant key, so it searches the committed vectors, which rank identically to Qdrant Cloud on every dev question.

## How it works

1. **Ingestion** (`rag/fetch_docs.py`, `rag/chunk.py`): FastAPI docs pinned to one commit, English pages only. A heading-aware markdown chunker resolves the docs' code-include directives and keeps each chunk's page anchor, so every citation links to the exact section on fastapi.tiangolo.com.
2. **Loaders** (`rag/document.py`, `rag/loaders/`): markdown, PDF and HTML each load into one `Document` model (text plus sections with headings, anchors and character spans), so chunking and retrieval work the same for any input. Try it on any file: `python -m rag.ingest path/to/file.pdf` prints the sections, chunk sizes and what was dropped.
3. **Chunking** (`rag/chunk.py`, `rag/chunkers.py`, `rag/chunk_stats.py`): four strategies behind one interface: heading-aware (what the live demo serves), fixed size with overlap, recursive (paragraph, then sentence, then word), and semantic (splits where the meaning of neighboring sentences changes, using the same bge-small model; `--compare --semantic`). Every chunk records its character span in the document, so chunk quality can be measured. Compare them on any file with `python -m rag.ingest path/to/file --compare`. On the FastAPI "Bigger Applications" page (code included, size 256, overlap 32):

   | strategy | chunks | chunks crossing a section | code blocks cut |
   |---|---|---|---|
   | heading | 31 | 0 | 1 |
   | fixed | 24 | 16 | 3 |
   | recursive | 25 | 17 | 1 |

4. **Retrieval** (`rag/bm25.py`, `rag/hybrid.py`, `rag/qdrant_store.py`): dense search with bge-small (ONNX, vectors built offline) on **Qdrant Cloud**, with BM25 over chunk text plus its heading path as the fallback. The staged bake-off (P1e) chose dense alone over BM25 fused by reciprocal rank fusion (`RETRIEVAL=hybrid` still serves the fused version). The Qdrant connection opens and the model loads in the background; until both are ready, if either fails, or if a query to Qdrant fails or times out (5 s), BM25 answers. The P1c spot check below compared BM25 with hybrid. In a spot check of 8 questions that avoid the docs' own words (anecdotal; the golden set in P1d measures properly), BM25 found the right page in its top 4 for 5 and hybrid for 8 (for the login question, any page under `tutorial/security/` counts):

   | question | BM25 top 4 | hybrid top 4 |
   |---|---|---|
   | let my API accept calls from a web page on another domain | no CORS page | CORS page 3rd |
   | do some work after the reply has already been sent | no | background tasks 2nd |
   | check that a number in the URL is positive | no | numeric path validations 1st |
5. **Generation** (`rag/generate.py`, `rag/llm.py`): Groq `openai/gpt-oss-120b`. The prompt allows only facts from the numbered passages, requires `[n]` citations, and defines one exact abstention sentence.
6. **API** (`backend/app.py`): FastAPI streams Server-Sent Events (`citations`, `token`, `cited`, `done`, `error`). Per-client rate limit, global daily cap, input length limit, and CORS locked to the frontend origin.
7. **Frontend** (`frontend/`): Next.js chat page that streams the answer, highlights the passages it cites, and shows a wake-up message while the free backend starts.

Measured on the live service: first token in under 1 second; about 750 tokens per request.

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

To rebuild the corpus from source: `python -m rag.fetch_docs` then `python -m rag.build_chunks`.

Qdrant (P1e, installed by the `dev` extra): `python -m rag.qdrant_index` loads the committed chunks and vectors into a local Qdrant folder (`.qdrant/`, in-process, no server), then `python -m evals.run_retrieval --systems hybrid,qdrant-ours,qdrant-hybrid` scores the Qdrant systems. To use Qdrant Cloud or a Qdrant server instead, put `QDRANT_URL` and `QDRANT_API_KEY` in `.env` and add `--env-file .env` to both commands (scripts never read `.env` on their own); the results record which Qdrant answered under `settings.qdrant_target`. Steps: `docs/DEPLOYMENT.md`, "Switching to Qdrant Cloud".

## Deployment

- Backend: Docker on a Render free web service, described by `render.yaml`. `GROQ_API_KEY` and `ALLOWED_ORIGIN` are set in the Render dashboard, never committed.
- Frontend: Vercel Hobby, root directory `frontend`, with `NEXT_PUBLIC_API_URL` set to the backend URL before the first build.
- Details, free-tier limits, and measurements: `docs/DEPLOYMENT.md`.

## Roadmap

- **P1:** loaders for markdown, PDF and web pages; several chunking strategies; dense retrieval with rank fusion; reranking measured offline; a golden question set; an ablation table with confidence intervals.
- **P1b:** an Ingestion Lab page: upload a document or paste a URL and see how it is loaded, chunked and retrieved, step by step.
- **P2:** generation metrics, an LLM judge calibrated against human labels on a held-out split, bias tests.
- **P3:** a CI gate that fails a pull request only on statistically significant regressions.
- **P3b:** a lab audit that compares chunking strategies on your own document.
- **P4–P6:** demo hardening, an `/evals` dashboard, and a feedback loop from flagged answers to new test cases.

Design and planning documents: `PLAN.md`, `docs/ARCHITECTURE.md`, `docs/EVAL_STRATEGY.md`, `docs/DECISIONS.md`.

## License

MIT (see `LICENSE`). The FastAPI documentation in `data/` is MIT-licensed by its authors (`data/LICENSE-fastapi.txt`).
