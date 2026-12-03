# Architecture

## Components

```
                 Vercel (Next.js)                         Render web service (Docker, FastAPI)
  user ───►  /  chat  ──── SSE stream ───────────►  /query  ──► safety ──► pipeline ──► LLM
             /evals  ◄── results JSON (GitHub)         │          (rate limit,   │        (Groq)
                                                       │           Turnstile,    │
                                                       │           caps, PII)    ├─ BM25 (bm25s)
                                                       ▼                         ├─ dense (bge-small + FAISS)
                                                   Langfuse (traces)             ├─ RRF fusion
                                                                                 └─ cross-encoder rerank

  GitHub Actions: ci-smoke (PR) · nightly-eval (main) · deploy-space
       └── evals/ → results/latest.json, history.jsonl  ──►  /evals page
```

## Repo layout

```
rag-eval-gate/
  data/            fetch_docs.py (pinned SHAs), chunks.jsonl (generated), raw/ (gitignored)
  rag/             document.py, loaders/ (markdown, pdf, html, registry), ingest.py,
                   chunk.py, bm25.py, dense.py, fusion.py, generate.py,
                   pipeline.py, build_index.py, config.py
  backend/         app.py, safety.py, tracing.py, Dockerfile
  evals/
    golden/        v1.jsonl (dev), test.jsonl (held-out), unanswerable.jsonl, injection.jsonl
    metrics/       retrieval.py, generation.py, stats.py
    judge/         prompts/, judge.py, calibrate.py, bias_tests.py, human_labels.jsonl
    ablate.py, run_eval.py, ci_gate.py, promote_failure.py
    results/       baseline.json, latest.json, history.jsonl
  frontend/        Next.js app: / (chat), /evals (dashboard)
  .github/workflows/  ci-smoke.yml, nightly-eval.yml, deploy-space.yml
  docs/            architecture, eval strategy, deployment, decisions, tasks
```

## Retrieval pipeline

1. Query arrives. (A `project` metadata filter was planned for three doc sets; the benchmark is FastAPI only since D16, so there is no filter.)
2. BM25 (`bm25s` or `rank_bm25`) and dense search (`bge-small-en-v1.5`, FAISS flat inner product) each return top N.
3. Reciprocal Rank Fusion with k=60 merges the two lists.
4. Cross-encoder rerank (`bge-reranker-base`, top 20 to 30 in, top 6 to 8 out). Benchmark latency on CPU; fall back to a MiniLM cross-encoder if p95 is too high.
5. Generator receives numbered chunks, must cite as `[n]`, and must abstain when context does not support an answer.
6. Response streams over SSE with a final message listing citations (source file, heading anchor, snippet).

## Loaders and the Document model (P1a, D14, D16)

Every input format goes through one interface: a loader turns bytes into a `Document` (`rag/document.py`), which holds the extracted text plus ordered sections. Each section carries its heading path, anchor, character span, body offset and, for paged formats, the page number. Chunkers, indexes and the Ingestion Lab only see `Document`, so a new format needs only a new loader.

```
 .md / .markdown ──► rag/loaders/markdown.py ─┐
 .pdf            ──► rag/loaders/pdf.py      ─┼──► Document ──► rag/chunk.py (chunk_document) ──► chunks
 .html / .htm    ──► rag/loaders/html.py     ─┘      rag/loaders/registry.py picks the loader by suffix
 image (later)   ──► OCR or vision loader
```

- **Markdown:** sections at `#`, `##`, `###` outside fenced code (CommonMark fence rules); explicit heading ids (`{ #id }`, `{#id}`); optional front matter removal for uploads; FastAPI code includes resolved for the benchmark corpus.
- **PDF** (pypdf): one section per page, linked as `file.pdf#page=N`; heading paths from the PDF outline; repeated header and footer lines removed; scanned PDFs load as empty documents with a warning; unreadable or password-protected files raise `LoadError`.
- **HTML** (BeautifulSoup): main content only (`main`, `role=main`, largest `article`, else `body`); scripts, navigation, hidden elements and page furniture removed; sections at `h1`–`h3` built straight from the DOM, using element ids as anchors. No network access; URL fetching belongs to the Lab (P1b).
- `python -m rag.ingest <file>` prints what each stage did: loader, sections, chunk sizes, drops and warnings.
- The chat server never imports the PDF and HTML loaders at startup (a test enforces this), to keep memory low on Render.

## Data and index

- Source: the FastAPI docs under `docs/en`, at the pinned commit recorded in `data/SOURCES.md` (D16).
- Chunking: heading-aware markdown splitter. Ablate 256, 512, 1024 tokens with and without overlap.
- Code includes: resolve `{* ../../docs_src/... *}` style directives so code-heavy answers have context. Decide after inspecting raw files in P0.
- API reference pages built by mkdocstrings may be empty stubs in raw markdown; ingest docstrings from source or exclude those pages (decide in P0).
- Index artifact is keyed by hash(chunks, embedding model, chunk config). CI builds it once; the Docker image uses the same artifact, so the numbers on `/evals` describe exactly what is deployed.

## Gold labels

Gold is stored at section level (source file plus heading anchor), not chunk id. A retrieval hit is any retrieved chunk that falls inside a gold section. This keeps chunking ablations comparable. Multi-hop questions have a set of gold sections.

## Models (config-driven, pinned and recorded per run)

| Role | Default | Notes |
|---|---|---|
| Embeddings | `bge-small-en-v1.5` | Local, CPU |
| Reranker | `bge-reranker-base` | Local, CPU, latency-checked |
| Generator | Groq open-weight model | Verify current model name at build time |
| Judge | Gemini free-tier model | Must be a different provider from the generator |
| Reference judge (optional, offline) | Paid Anthropic/OpenAI model | Comparison only, never ground truth |

## Observability

Langfuse Cloud free. One span per stage (filter, bm25, dense, fuse, rerank, generate) with latency and token cost. User queries are PII-redacted before they reach logs or traces. BYOK headers are stripped before logging.
