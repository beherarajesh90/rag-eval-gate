# Architecture

## Components

As deployed (the README has the same picture as a diagram):

```
  Vercel (Next.js)              Render web service (Docker, FastAPI)
  /        chat  ── SSE ──►  /query ──► limits (per client, per day, length) ──► retriever ──► Groq
  /evals   static, built         │                                                  │
           from evals-summary    │                                                  ├─ dense: bge-small (ONNX, on Render)
           .json at deploy       │                                                  │         + Qdrant Cloud search
                                 │                                                  └─ BM25 fallback (in process)
                    ── POST ──►  /feedback ──► redact ──► Qdrant Cloud `feedback-v1`
                                                               │
                                       evals/promote_failure.py ◄┘  (local; drafts for the owner)

  GitHub Actions: retrieval-check and ci-smoke (every PR, no secrets) · qdrant-keepalive (daily) · corpus-watch (weekly)
```

Signed-in staff (optional, D27): the browser sends an access token with `/query`; `backend/auth.py` verifies it, and `rag/access.py` searches a second, in-process index of `data/internal/` beside the public one. Anonymous requests never touch that index.

Planned and not built yet: Turnstile, sending traces to a collector, and the nightly answer evaluation (P3, P4).

## Repo layout

```
rag-eval-gate/
  data/            chunks.jsonl, dense/ (committed bge-small vectors), SOURCES.md; raw/ is git-ignored
  rag/             fetch_docs, document + loaders/ (markdown, pdf, html), chunk, chunkers, chunk_stats, ingest,
                   build_chunks, bm25, sparse, embed, build_vectors, dense, fusion, hybrid,
                   qdrant_store, qdrant_index, qdrant_ping, generate, llm, pipeline, redact, config
  backend/         app.py (FastAPI), limits.py, feedback.py, lab.py (Ingestion Lab API)
  evals/
    golden/        schema.py, v0/items.jsonl (dev and test split in each item), worksheet.py
    metrics/       retrieval.py, stats.py (bootstrap, paired deltas)
    run_retrieval, ablate, bakeoff (+ embedders, embed_cache, bakeoff_store, select),
    ci_gate, summary, review, candidates, promote_failure
    results/       baseline.json, ablation-dev.json, bakeoff-dev.json, bakeoff-test.json, qdrant-dev.json
  frontend/        Next.js: / (chat), /evals (results), /lab (Ingestion Lab); src/data/evals-summary.json is generated
  tests/           pytest suite (frontend tests live in frontend/src/lib/*.test.ts)
  .github/workflows/  retrieval-check.yml, qdrant-keepalive.yml
  Dockerfile, render.yaml, constraints.txt
  docs/            architecture, eval strategy, deployment, decisions, tasks, work log
```

## Retrieval pipeline

1. Query arrives. (A `project` metadata filter was planned for three doc sets; the benchmark is FastAPI only since D16, so there is no filter.)
2. Dense search (served since P1e part 3, `RETRIEVAL=dense`): the question is embedded on Render with fastembed's ONNX `BAAI/bge-small-en-v1.5` (`rag/embed.py`, one thread, BGE's retrieval instruction prepended) and searched on Qdrant Cloud (`rag/qdrant_store.py`; 1193 x 384 vectors, the same ones committed in `data/dense/`). The staged bake-off chose dense alone over fusion (`docs/DECISIONS.md`, "P1e bake-off findings").
3. BM25 (`bm25s`, `rag/bm25.py`) answers while the model loads or the store opens, when either fails, and for any query whose Qdrant search fails or takes over 5 s. When the top dense cosine is below `MIN_DENSE_SCORE` (0.64), the BM25 results are used instead. When BM25 also finds nothing, the retriever returns nothing, so nonsense abstains without an LLM call. A question with no searchable words ("how?") returns nothing at once. `RETRIEVAL=hybrid` serves BM25 and dense fused by Reciprocal Rank Fusion with k=60 (`rag/fusion.py`, `rag/hybrid.py`), which was the live system until P1e part 3.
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
- **HTML** (BeautifulSoup): main content only (`main`, `role=main`, largest `article`, else `body`); scripts, navigation, hidden elements and page furniture removed; sections at `h1`–`h3` built straight from the DOM, using element ids as anchors. The loader makes no network access; the Lab fetches links itself, behind the checks in `backend/url_fetch.py`.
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

`python -m rag.ingest --compare` on the FastAPI "Bigger Applications" page (code included, size 256, overlap 32), from P1b:

| strategy | chunks | chunks crossing a section | code blocks cut |
|---|---|---|---|
| heading | 31 | 0 | 1 |
| fixed | 24 | 16 | 3 |
| recursive | 25 | 17 | 1 |

Before the golden set existed, a P1c spot check compared BM25 and hybrid on 8 questions that avoid the docs' own words. This check is anecdotal; P1d measures properly. BM25 found the right page in its top 4 for 5 of the 8 questions, and hybrid for all 8. For the login question, any page under `tutorial/security/` counts. Three of them:

| question | BM25 top 4 | hybrid top 4 |
|---|---|---|
| let my API accept calls from a web page on another domain | no CORS page | CORS page 3rd |
| do some work after the reply has already been sent | no | background tasks 2nd |
| check that a number in the URL is positive | no | numeric path validations 1st |

### Serving dense retrieval

- Corpus vectors are built offline (`python -m rag.build_vectors`: 714 s and a 1252 MB peak for 1193 chunks locally) and committed with `meta.json` (model, fastembed version, count, chunk digest). `python -m rag.qdrant_index` uploads them to Qdrant (Cloud with `--env-file .env`) and checks the count and the ranking against exact numpy search.
- The Docker build downloads the model into the image; the runtime sets `HF_HUB_OFFLINE=1` and `OMP_NUM_THREADS=1`.
- The model loads and the Qdrant client opens in a background thread (5 s client timeout). The server compares Qdrant's point 0 with the committed row before trusting the store, and checks its own embedding of chunk 0 against the committed vector (cosine 0.99 or more), as a guard against a changed model download. The committed matrix is read only for these checks; it is never searched in serving.
- Until both are ready, if either fails, or if a query to Qdrant fails, BM25 answers. `/health` reports `"retrieval": "dense"` (or `"hybrid"` under `RETRIEVAL=hybrid`), or `"bm25"` with the dense state (`loading` or `off`) and a reason. Query-time failures are counted as `query_embed_failures`. A failed open leaves BM25 serving until the next restart; it never stops the server. `RETRIEVAL=bm25` turns dense off.

## Data and index

- Source: the FastAPI docs under `docs/en`, at the pinned commit recorded in `data/SOURCES.md` (D16).
- Chunking: heading-aware for the live demo. The ablation compares fixed and recursive chunks at 256 and 512 tokens against it (see "Chunking strategies").
- Code includes: `{* ../../docs_src/... *}` directives are resolved at chunking time, so code-heavy answers have the code (findings in `docs/DECISIONS.md`, "Task 2 ingestion findings").
- Eval/deploy parity today: CI and the backend read the same committed `data/chunks.jsonl` and `data/dense/` vectors, and the CI gate scores a `served` system built by the same class and settings as the backend. Both digests are printed on `/evals`. Planned, not built: a single hash-keyed index artifact shared by CI and the Docker image (`docs/TASKS.md`, P1e).

## Gold labels

Gold is stored at section level (source file plus heading anchor), not chunk id. A retrieval hit is any retrieved chunk that falls inside a gold section. This keeps chunking ablations comparable. Multi-hop questions have a set of gold sections.

## Models (config-driven, pinned and recorded per run)

| Role | Default | Notes |
|---|---|---|
| Embeddings | `BAAI/bge-small-en-v1.5` (fastembed ONNX) | Chosen by the P1e bake-off; CPU on Render |
| Reranker | none live (D15) | `bge-reranker-v2-m3` and ColBERT measured offline; neither separated |
| Generator | Groq `openai/gpt-oss-120b` | Pinned in `rag/config.py` |
| Judge (P2, not built) | Gemini free-tier model | Must be a different provider from the generator |
| Reference judge (optional, offline) | Paid Anthropic/OpenAI model | Comparison only, never ground truth |

## Observability

Today: Render logs record retrieval mode, latency and hit count per query, without the question text. Planned (P4): Langfuse Cloud free, one span per stage (filter, bm25, dense, fuse, rerank, generate) with latency and token cost. User queries are PII-redacted before they reach logs or traces. BYOK headers are stripped before logging.
