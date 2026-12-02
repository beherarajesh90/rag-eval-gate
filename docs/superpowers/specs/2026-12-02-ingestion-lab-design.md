# Design: Ingestion Lab (load, chunk, retrieve, audit any document)

Date: 2026-12-02. Status: approved by the owner on 2026-12-02 (decision D14). Extends `2026-12-02-rag-eval-gate-design.md`; everything there still holds unless this document says otherwise.

## Intent and why

The owner wants the project to show the RAG mechanisms themselves, loading and chunking in particular, not only answers over a fixed corpus. They also want something a recruiter or a member of the public can try on their own material: upload a document or give a link, and see what happens to it.

A plain "upload a PDF and chat with it" feature is the most common RAG portfolio piece and would not stand out. So uploads feed an inspector that makes each pipeline stage visible, and they end in a quality report built on the project's existing evaluation engine. The pitch: "see how your document is loaded, chunked and retrieved, and find out whether RAG works on it before you ship it."

## Goals

- A loader interface with adapters for markdown, PDF and HTML (web page URL). The same interface later takes an image adapter.
- Several chunking strategies behind one interface, compared both on the fixed benchmark and on a visitor's document.
- A public **Ingestion Lab** page with four steps:
  1. **Load:** extracted text, detected structure (headings, pages, tables, code), what was dropped (navigation, boilerplate, repeated headers and footers), which loader ran.
  2. **Chunk:** pick a strategy; chunk boundaries shown over the text; chunk count, size distribution, and split code blocks or tables.
  3. **Retrieve:** ask a question; see which chunks each method returns (BM25, dense, hybrid, reranked) with scores.
  4. **Audit:** auto-generated questions compare chunking strategies by retrieval hit rate on that document; later, faithfulness and abstention from the calibrated judge.
- Steps 1 to 3 make no LLM calls.

## Non-goals

- Permanent storage of uploads, user accounts, or a shared knowledge base.
- Chatting with an uploaded document as the main feature (the retrieve step shows passages, not generated answers, until the audit phase).
- Images in the first version (later adapter).
- Replacing the fixed benchmark. FastAPI, Pydantic and Starlette stay the measured, human-labeled corpus; the golden set, judge calibration and CI gate keep using it.

## Anti-goals

- The lab becomes a file host or a proxy: anything uploaded is kept, served to others, or fetched from internal addresses.
- Audit numbers presented as verified. They come from synthetic questions and must say so.
- The lab drains the shared Groq quota.
- A lab feature that breaks the existing chat or the eval pipeline.

## Constraints

- Backend stays on Render free: 512 MB RAM, very small CPU share, sleeps after 15 minutes, disk wiped on restart. The owner requires free hosting and chose Render over paying for Hugging Face PRO (D13), so the host is treated as fixed: models must fit it (small, quantized or ONNX models), or move to a free hosted inference API. Changing the host is a new owner decision, not a builder fallback.
- Groq free tier: one 200,000 tokens/day pool shared by the demo and evals (`docs/DECISIONS.md`, item 8).
- New dependencies must have permissive licenses (MIT, BSD, Apache). No AGPL (this rules out PyMuPDF).
- Plain Python pipeline (D2): no LangChain or LlamaIndex loaders or splitters.
- Visitor content is never logged, traced, or written to disk by this system. It may be sent to the external model providers the lab uses (the audit's question generator, and a hosted embedding API if one is used). The upload page says so before upload, names the providers, and asks visitors not to upload confidential material. (Claude's call; the owner may tighten it.)

## Approaches considered

- **A. Upload anything and chat with it.** Rejected: common, weak signal, and uses LLM quota on every question.
- **B. Persistent personal knowledge base** (owner's PDFs, links, notes, stored permanently). Rejected: needs an external database to survive Render's disk wipes, and it is still "chat with my docs."
- **C. Ingestion Lab plus audit.** Chosen by Claude, at the owner's request ("I want you to decide"), after the owner said the goal is to showcase to recruiters and demonstrate loading and chunking. It makes the mechanisms visible, its first three steps cost no LLM quota, and the audit reuses the evaluation engine instead of competing with it.

## Decisions the owner made

- Sources: any document or link, including images eventually.
- Purpose: a public showcase for recruiters that demonstrates loading, chunking and related mechanisms.
- Claude chooses the product shape (approach C above).

## Design

### Document model

Every loader returns the same structure: a document with its full extracted text, plus an ordered list of sections. Each section carries a heading path, a character span into the full text, and source position (page number for PDF, anchor for HTML and markdown). It also carries a load report: loader name, what was dropped, and warnings. Chunkers work only on this structure, so any chunker works with any loader.

Gold for audit questions is a character span inside a section. A retrieved chunk is a hit if its span overlaps the gold span. This keeps the comparison fair across chunking strategies (same idea as D5, section-level gold).

### Loaders

- **Markdown:** the existing heading-aware parser, refactored behind the interface (FastAPI include directives stay supported).
- **PDF:** text with page numbers; headings inferred from font size where available; repeated page headers and footers removed.
- **HTML / URL:** main-content extraction (drop navigation, footers, cookie banners); headings from `h1`–`h6`.
- **Later:** image (OCR or a vision model).

### Chunking strategies

All behind one interface that maps a document plus parameters to chunks with character spans:

- fixed size in tokens, with overlap
- recursive (split on paragraph, then sentence, then word boundaries)
- heading-aware (current P0 behavior)
- semantic (split where embedding similarity between neighboring sentences drops)

### Lab sessions

- Each upload creates an in-memory session, visible only to the visitor who created it, deleted after 60 minutes or when evicted.
- A global cap on live sessions and total lab memory, with oldest-first eviction, so the lab cannot exhaust the 512 MB instance or starve the chat.
- Nothing is written to disk or logged; logs record only sizes, timings and outcomes.

### Limits and safety

- Upload: at most 5 MB; PDF at most 50 pages; extracted text at most about 300,000 characters. Parsing has a time limit.
- URL fetch: http and https only, ports 80 and 443. Resolve DNS and reject private, loopback, link-local, multicast and reserved addresses (IPv4 and IPv6). Connect to the checked address (no second lookup), re-check on every redirect, at most 3 redirects, at most 2 MB response, 10-second timeout.
- Per-client limits on lab ingestion, separate from the chat limits.
- Prompt injection inside an uploaded document can only affect that visitor's own session; the audit's generation prompt treats document text as data.

### Audit

- Questions are generated from the document's sections (not from any strategy's chunks), about 20 per document, each with a gold span. One question-generation call plus retrieval runs; retrieval itself needs no LLM.
- The report shows hit rate per chunking strategy and per retrieval method, with bootstrap confidence intervals, and says plainly that 20 synthetic questions give wide intervals.
- Scope in P3b (Claude's call, set by quota): live audits measure retrieval hit rate only, which costs one LLM call per audit. Faithfulness and abstention need an answer plus judge calls for every question and strategy (roughly 100 times the calls), so they appear only on the preset reports, computed offline with the judge calibrated in P2. Each report is labeled "auto-generated, unverified" and links to the calibration report.
- Live audits have a small daily cap. Two preset documents (one PDF, one web page, both openly licensed) have reports computed in advance and served without quota.

### Models in the lab

Strategies and methods that need a model (dense retrieval, the semantic chunker, the reranker) run in the lab only if the P1 benchmark shows they fit Render's RAM and CPU for a capped document, or through a free hosted API. Whatever does not fit is shown on the preset documents only (computed offline) and marked "preset only" in the lab, so the full comparison stays visible without a live model. BM25 and the fixed, recursive and heading-aware chunkers always run live.

### Abuse protection

Cloudflare Turnstile protects the lab's ingest endpoints from P1b, ahead of the P4 rollout for chat, because the lab makes uploads and URL fetching public.

## Roadmap change

- **P1:** loader interface plus markdown, PDF and HTML adapters; chunking strategies; Pydantic and Starlette docs; dense retrieval, RRF, reranker, project filter; golden v0; ablation table including chunking strategies; memory and latency benchmark on Render.
- **P1b (new):** Ingestion Lab steps 1 to 3 (load, chunk, retrieve), no LLM calls.
- **P2, P3:** unchanged (judge calibration, CI gate).
- **P3b (new):** audit step and preset reports.
- **P4 to P6:** unchanged. P4 also considers a keep-warm ping for the backend (check Render's terms first).
- **Later:** image adapter.

## Left to the builder

- Library choice per loader, within the license constraint.
- Exact chunker parameters and the semantic-split threshold (set by ablation).
- API shape of the lab endpoints.
- Session cap and memory budget numbers, from the P1 memory benchmark.
- For each model-backed strategy or method: local model, free hosted API, or preset-only (see "Models in the lab"), decided from the P1 benchmark. A local model qualifies if a capped document ingests in about 30 seconds without pushing the instance near 512 MB.
- Question-generation prompt and model, within the free quota.

## Open for the owner

Nothing blocking. Confirm the two preset documents when P3b starts.
