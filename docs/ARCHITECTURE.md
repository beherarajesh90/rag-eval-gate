# Architecture

## Components

```
                 Vercel (Next.js)                         Render web service (Docker, FastAPI)
  user ───►  /  chat  ──── SSE stream ───────────►  /query  ──► safety ──► pipeline ──► LLM
             /evals  ◄── results JSON (GitHub)         │          (rate limit,   │        (Groq)
                                                       │           Turnstile,    │
                                                       │           caps, PII)    ├─ BM25 (bm25s)
                                                       ▼                         ├─ dense (bge-small, numpy)
                                                   Langfuse (traces)             ├─ RRF fusion
                                                                                 └─ (rerank: offline only, D15)

  GitHub Actions: ci-smoke (PR) · nightly-eval (main) · deploy-space
       └── evals/ → results/latest.json, history.jsonl  ──►  /evals page
```

## Repo layout

```
rag-eval-gate/
  data/            fetch_docs.py (pinned SHAs), chunks.jsonl (generated), raw/ (gitignored)
  rag/             document.py, loaders/ (markdown, pdf, html, registry), ingest.py,
                   chunk.py, chunkers.py, chunk_stats.py, bm25.py, embed.py, build_vectors.py,
                   dense.py, fusion.py, hybrid.py, generate.py,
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
2. BM25 (`bm25s`, `rag/bm25.py`) and dense search (`rag/dense.py`) each return their top 20 candidates. Dense search embeds the question with fastembed's ONNX `BAAI/bge-small-en-v1.5` (`rag/embed.py`, one thread, BGE's retrieval instruction prepended) and takes a numpy dot product against the committed corpus vectors in `data/dense/` (1193 x 384; an ANN library such as FAISS buys nothing at this size).
3. Reciprocal Rank Fusion with k=60 merges the two lists (`rag/fusion.py`, `rag/hybrid.py`). If BM25 finds nothing, dense results are used only when the top cosine reaches `MIN_DENSE_SCORE` (0.64), so nonsense still abstains without an LLM call; a question with no searchable words left ("how?") returns nothing at once.
4. No live reranker (D15): no cross-encoder fits Render free at usable latency. The ablation measures reranking offline.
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
- `python -m rag.ingest <file>` prints what each stage did: loader, sections, chunk sizes, drops and warnings; `--strategy`, `--size`, `--overlap` and `--compare` show the chunking strategies.
- The chat server never imports the PDF and HTML loaders at startup (a test enforces this), to keep memory low on Render.

## Chunking strategies (P1b plan, D14)

`rag.chunkers.chunk(doc, strategy, size, overlap)` runs any strategy that needs no model on any `Document`:

- **heading** (`rag/chunk.py`): packs whole blocks of one section, never crossing a heading, and prefixes the heading. This is what the live demo serves; the FastAPI chunk digest test keeps it unchanged.
- **fixed**: windows of `4 * size` characters over the whole text, ending at whitespace where possible; overlap restarts at a word start.
- **recursive**: splits on blank lines, then lines, then sentences, then words, then characters, and merges pieces up to the size; overlap carries trailing pieces.
- **semantic** (`chunk_semantic`, library only for now): embeds sentence units (fenced code kept whole) and breaks where the distance between neighbors is above the 95th percentile. It takes the embedding function as a parameter; the dense-retrieval plan passes fastembed bge-small (D15). In the Lab it is preset-only unless the benchmark shows it fits live.

Every chunk carries `start` and `end`, a span into `Document.text` in Python string offsets (code points). Fixed, recursive and semantic chunk text is exactly `text[start:end]`; a heading chunk's span covers its body lines, not the heading prefix. Browsers index strings in UTF-16 units, so the Lab API must send text slices or convert offsets before highlighting. Chunks read from the committed `data/chunks.jsonl` have no spans (`-1`).

`rag.chunk_stats.chunk_stats(doc, chunks)` reports sizes, coverage of non-whitespace section-body text (heading lines excluded, since heading chunks repeat them as a prefix), overlap ratio, chunks that cross a section boundary, and fenced code blocks and tables cut across chunks (`None` where the loader keeps no such markup: no code fences in PDF or HTML text, no tables in PDF text). `python -m rag.ingest <file> --compare` prints these for every strategy.

Scoring rule for the ablation (P1d): a span-based chunk is a hit when its span overlaps the gold section's span, never by its `anchor`, which only names the section where the chunk starts.

### Serving dense retrieval

- Corpus vectors are built offline (`python -m rag.build_vectors`: 714 s and a 1252 MB peak for 1193 chunks locally) and committed with `meta.json` (model, fastembed version, count, chunk digest). The server loads them only if every field matches the served chunks.
- The Docker build downloads the model into the image; the runtime sets `HF_HUB_OFFLINE=1` and `OMP_NUM_THREADS=1`.
- The model loads in a background thread. Until it is ready, if it fails, if its embedding of chunk 0 differs from the committed row (cosine below 0.99, a guard against a changed model download), or if a query embedding fails, BM25 answers alone. `/health` reports `"retrieval": "hybrid"`, or `"bm25"` with `dense` (`loading` or `off`) and a reason. Query-time embedding failures are counted in `/health` as `query_embed_failures`. A damaged or mismatched `data/dense` turns dense off; it never stops the server. `RETRIEVAL=bm25` turns dense off.

## Data and index

- Source: the FastAPI docs under `docs/en`, at the pinned commit recorded in `data/SOURCES.md` (D16).
- Chunking: heading-aware for the live demo; the ablation compares all strategies (see "Chunking strategies") at 256, 512 and 1024 tokens, with and without overlap for fixed and recursive.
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
