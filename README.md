# rag-eval-gate

Retrieval-augmented question answering over the FastAPI documentation, with numbered citations and an honest "I can't answer that" when the docs don't cover a question. The goal of the project is the evaluation around it: a human-calibrated LLM judge and a CI gate that blocks quality regressions. Those arrive in later phases (see Roadmap).

- **Live demo:** https://rag-eval-gate-ivory.vercel.app
- **Backend API:** https://rag-eval-gate-h3ln.onrender.com (`GET /health`, `POST /query`). The free instance sleeps when idle; the first request can take about a minute.

## Status

P0, the walking skeleton, is deployed end to end on free tiers: FastAPI docs only, BM25 retrieval, one LLM call per question, streamed answers with citations.

## How it works

1. **Ingestion** (`rag/fetch_docs.py`, `rag/chunk.py`): FastAPI docs pinned to one commit, English pages only. A heading-aware markdown chunker resolves the docs' code-include directives and keeps each chunk's page anchor, so every citation links to the exact section on fastapi.tiangolo.com.
2. **Loaders** (`rag/document.py`, `rag/loaders/`): markdown, PDF and HTML each load into one `Document` model (text plus sections with headings, anchors and character spans), so chunking and retrieval work the same for any input. Try it on any file: `python -m rag.ingest path/to/file.pdf` prints the sections, chunk sizes and what was dropped.
3. **Chunking** (`rag/chunk.py`, `rag/chunkers.py`, `rag/chunk_stats.py`): four strategies behind one interface: heading-aware (what the live demo serves), fixed size with overlap, recursive (paragraph, then sentence, then word), and semantic (splits where the meaning of neighboring sentences changes, using the same bge-small model; `--compare --semantic`). Every chunk records its character span in the document, so chunk quality can be measured. Compare them on any file with `python -m rag.ingest path/to/file --compare`. On the FastAPI "Bigger Applications" page (code included, size 256, overlap 32):

   | strategy | chunks | chunks crossing a section | code blocks cut |
   |---|---|---|---|
   | heading | 31 | 0 | 1 |
   | fixed | 24 | 16 | 3 |
   | recursive | 25 | 17 | 1 |

4. **Retrieval** (`rag/bm25.py`, `rag/dense.py`, `rag/hybrid.py`): BM25 over chunk text plus its heading path, and dense search with bge-small (ONNX, vectors built offline), fused with reciprocal rank fusion. The model loads in the background; until it is ready, or if it fails, BM25 answers alone. In a spot check of 8 questions that avoid the docs' own words (anecdotal; the golden set in P1d measures properly), BM25 found the right page in its top 4 for 5 and hybrid for 8 (for the login question, any page under `tutorial/security/` counts):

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
