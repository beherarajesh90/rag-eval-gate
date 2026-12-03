# P1b: Chunking Strategies Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Four chunking strategies behind one interface (heading-aware, fixed with overlap, recursive, semantic), every chunk carrying a character span into its `Document`, chunk statistics that expose what each strategy does to a document, and `python -m rag.ingest --compare` to show the strategies side by side, without changing a single FastAPI chunk.

**Architecture:** `Chunk` gains `start` and `end`, a span into `Document.text`. The existing heading-aware chunker (`rag/chunk.py`) keeps its output and only adds spans. New strategies live in `rag/chunkers.py` and work on spans directly, so a fixed or recursive chunk's text is exactly `doc.text[start:end]`. The semantic chunker takes an injected embedding function; the real embedder (fastembed bge-small, D15) is wired in by the dense-retrieval plan, so this plan tests the algorithm with a fake. `rag/chunk_stats.py` measures each result: sizes, coverage, chunks that cross a section boundary, and fenced code blocks split across chunks. These numbers feed the Lab's chunk view (TASKS "P1b: Ingestion Lab") and the chunking ablation (P1d).

**Tech Stack:** Python 3.12, numpy (already a dependency). No new packages.

**Spec:** `docs/superpowers/specs/2026-12-02-ingestion-lab-design.md`, section "Chunking strategies" and "Models in the lab" (D14). Decisions: D5 (section-level gold), D15 (fastembed, vectors offline), D16 (FastAPI-only benchmark).

**Naming:** "P1b" here is the plan letter used by the P1a plan. It is not the "P1b: Ingestion Lab" section of `docs/TASKS.md`, which is a later plan.

**Later P1 plans (not here):** P1c dense retrieval and RRF (wires the real embedder into the semantic chunker); P1d golden v0, metrics, ablation (including chunking strategies), CI. P1d must score span-based strategies by overlap between the chunk span and the gold section's span, never by `chunk.anchor`: a fixed chunk that starts in section A but is mostly B carries A's anchor, and scoring by anchor would bias the ablation toward the heading strategy. The Ingestion Lab plan (URL fetching with SSRF checks, upload and parse limits, Turnstile, Lab page) comes after P1c and P1d.

## Global Constraints

- Work only inside the `rag-eval-gate` repo; run `git rev-parse --show-toplevel` before every commit or push.
- Plain Python (D2): no LangChain, LlamaIndex or text-splitter libraries.
- FastAPI chunks stay byte-identical: 1193 chunks, digest `837d7f3ac48f95e356805b89a161492c0c0f8261056eb600c4ee87c7f6f316ad` (`tests/test_fastapi_snapshot.py`; the digest covers id, project, source, heading_path, anchor, url and text, not spans).
- Do not regenerate `data/chunks.jsonl`. The committed file has no span fields; `read_chunks` must still load it (spans default to `-1`).
- Sizes are in approximate tokens, `approx_tokens(text) = ceil(len(text) / 4)`, as in `rag/chunk.py`. A chunk of size `S` holds at most `4 * S` characters.
- Spans are Python string offsets (code points) into `Document.text`, half-open `[start, end)`. Record in `docs/ARCHITECTURE.md` that the Lab API must send text slices or convert offsets, because browsers index strings in UTF-16 units.
- No network I/O and no model downloads in this plan. Tests use a fake embedder.
- `rag.loaders.pdf`, `rag.loaders.html` and `rag.loaders.registry` stay out of the chat startup import path (existing test). The chunkers are pure Python and may be imported anywhere.
- No code pushes before Task 7: pushes touching `rag/**` trigger a Render deploy of the live demo. Docs-only pushes are fine.
- Docs and commits in normal prose, with the session's commit trailers.

## Review Focus

1. An empty or whitespace-only `Document`: every strategy returns `[]` and `chunk_stats` returns zero counts with no division error. Tests in Tasks 2, 3, 4 and 5.
2. Text with no separators (one 100 KB run without spaces, as in base64 blobs or minified code): fixed and recursive hard-cut it, every chunk is within size, and the loop always advances even with overlap. Tests in Tasks 2 and 3.
3. Invalid parameters (`size < 16`, `overlap < 0`, `overlap * 2 > size`, overlap on the heading strategy, unknown strategy name) raise `ValueError` with a readable message, never loop or return garbage. Test in Task 2.
4. Span invariants for every strategy on markdown, PDF and HTML documents: `0 <= start < end <= len(text)` and chunks ordered by `start`. Fixed, recursive and semantic chunks together cover every non-whitespace character; heading chunks cover every non-whitespace character of the section bodies (heading lines are outside spans by design). Tests in Tasks 1, 2, 3 and 4.
5. Large input: fixed and recursive chunk 1 MB of prose in under 2 seconds (the Lab will run them live on capped uploads). Tests in Tasks 2 and 3.

---

### Task 1: Chunk spans, heading strategy spans

**Files:**
- Modify: `rag/types.py` (`Chunk`)
- Modify: `rag/chunk.py` (`chunk_document`)
- Test: `tests/test_chunk_spans.py`

**Interfaces:**
- Produces: `Chunk.start: int = -1`, `Chunk.end: int = -1`, added after `text`. `-1` means "unknown" (chunks read from the committed `data/chunks.jsonl`).
- Produces: `chunk_document(doc, max_tokens=500)` unchanged in signature and output text; each chunk's span covers the section body lines it packed (from the first packed line's start to the last packed line's end). The heading prefix is not inside the span.

- [ ] **Step 1: Write the failing tests** in `tests/test_chunk_spans.py`:
  - `test_heading_chunk_span_contains_its_body_lines`: for a markdown doc with three sections, one long enough to split into several chunks, every non-blank line of each chunk's text after the header line appears in `doc.text[c.start:c.end]`, and `doc.text[c.start:c.end]` does not start with the heading line.
  - `test_heading_span_of_part_that_starts_and_ends_with_a_fence`: a section whose packed part is a fenced block (opening line ```` ```Python ````, closing line ```` ``` ````): the span ends exactly after the closing fence line, not inside the opening one.
  - `test_heading_spans_cover_all_body_text`: every non-whitespace character of every section body lies inside some chunk span.
  - `test_heading_chunk_spans_are_ordered_and_in_bounds`: same doc, `0 <= c.start < c.end <= len(doc.text)` and starts strictly increase.
  - `test_heading_spans_for_pdf_and_html`: a PDF from `make_pdf` (2 pages) and a small HTML page; same invariants as above.
  - `test_read_chunks_without_spans_defaults_to_minus_one`: write a JSONL line without `start`/`end`, `read_chunks` returns a chunk with `start == end == -1`.
- [ ] **Step 2: Run** `.venv/Scripts/python -m pytest tests/test_chunk_spans.py -q`. Expected: FAIL (`Chunk` has no `start`).
- [ ] **Step 3: Implement.** Add the two fields. In `chunk_document`, locate each packed part inside the section body with a running cursor: find every line of the part in order, each search starting at the end of the previous line's match (searching for only the first and last line breaks on fences, because ```` ``` ```` matches inside ```` ```Python ````); the span runs from the first line's match to the last line's match end; offsets are relative to `section.body_start`. Packed lines (and hard-wrapped pieces of a line) are substrings of the body, so the search always succeeds; if it does not, fall back to the section body span. Do not change `_blocks`, `_pack` or the text built for each chunk.
- [ ] **Step 4: Run** `.venv/Scripts/python -m pytest -q`. Expected: all pass, including `tests/test_fastapi_snapshot.py` (digest unchanged).
- [ ] **Step 5: Commit** `feat: character spans on chunks`.

### Task 2: Strategy interface and fixed-size chunker

**Files:**
- Create: `rag/chunkers.py`
- Test: `tests/test_chunkers.py`

**Interfaces:**
- Consumes: `chunk_document`, `approx_tokens` from `rag/chunk.py`; `Chunk` with spans (Task 1).
- Produces: `LIVE_STRATEGIES: tuple[str, ...] = ("heading", "fixed", "recursive")` (runnable without a model).
- Produces: `chunk(doc: Document, strategy: str = "heading", *, size: int = 500, overlap: int = 0) -> list[Chunk]`. Validates parameters, then dispatches. `heading` calls `chunk_document(doc, max_tokens=size)`.
- Produces: `chunk_fixed(doc: Document, *, size: int, overlap: int) -> list[Chunk]`.
- Produces: `_make_chunk(doc, strategy, n, start, end) -> Chunk` shared by the span-based strategies: trims surrounding whitespace by moving the span inward, `text = doc.text[start:end]`, `heading_path` and `anchor` from the section containing `start` (found with `bisect` on section starts, not a scan), `url = f"{doc.url}#{anchor}"` (or `doc.url` when the anchor is empty), `id = f"{doc.project}:{doc.source}#{strategy}-{n}"`.

- [ ] **Step 1: Write the failing tests** in `tests/test_chunkers.py`:
  - `test_fixed_chunks_are_exact_slices_within_size`: on a multi-section markdown doc, for size 32 and overlap 8, every chunk has `c.text == doc.text[c.start:c.end]` and `len(c.text) <= 128`.
  - `test_fixed_overlap_repeats_text`: consecutive chunks overlap (`next.start < prev.end`) when overlap > 0, and do not overlap when overlap is 0.
  - `test_fixed_breaks_at_whitespace`: with ordinary prose, no chunk starts or ends inside a word (the character before `start` and at `end` is whitespace or a text boundary).
  - `test_fixed_hard_cuts_text_without_spaces`: `"x" * 100_000` with size 64 and overlap 16 yields chunks of at most 256 characters that cover the text and finishes.
  - `test_fixed_chunk_metadata_from_containing_section`: a chunk starting inside section "B" has `heading_path` ending in "B" and a URL ending in `#b`.
  - `test_empty_document_yields_no_chunks`: for each strategy in `LIVE_STRATEGIES`, a whitespace-only document gives `[]`.
  - `test_invalid_parameters_raise` (parametrized): `size=8`; `overlap=-1`; `size=64, overlap=40`; `strategy="heading", overlap=10`; `strategy="nope"`. Each raises `ValueError`.
  - `test_fixed_is_fast_on_one_megabyte`: 1 MB of repeated prose sentences chunks in under 2 seconds.
  - `test_fixed_covers_all_text`: every non-whitespace character index lies inside some chunk span.
- [ ] **Step 2: Run** `.venv/Scripts/python -m pytest tests/test_chunkers.py -q`. Expected: FAIL (module missing).
- [ ] **Step 3: Implement.** Validation: `size >= 16`, `overlap >= 0`, `overlap * 2 <= size`, no overlap for `heading`, known strategy name; messages name the bad value. Fixed: windows of `4 * size` characters over the whole text, ignoring sections; end snapped back to the last whitespace inside the window when there is one in its second half, else a hard cut; next window starts at `end - 4 * overlap`, snapped forward to the next word start, and always strictly after the previous start.
- [ ] **Step 4: Run** `.venv/Scripts/python -m pytest -q`. Expected: all pass.
- [ ] **Step 5: Commit** `feat: chunking strategy interface and fixed-size chunker`.

### Task 3: Recursive chunker

**Files:**
- Modify: `rag/chunkers.py`
- Test: `tests/test_chunkers.py`

**Interfaces:**
- Produces: `chunk_recursive(doc: Document, *, size: int, overlap: int) -> list[Chunk]`, dispatched by `chunk(doc, "recursive", ...)`.
- Produces: `_split_spans(text: str, start: int, end: int, limit: int, seps: tuple[str, ...]) -> list[tuple[int, int]]`, contiguous pieces each at most `limit` characters; reused by the semantic chunker (Task 4) to split oversized segments.

- [ ] **Step 1: Write the failing tests:**
  - `test_recursive_prefers_paragraph_boundaries`: three paragraphs of about 60 tokens each, size 100: no chunk ends inside a paragraph unless that paragraph alone exceeds the size.
  - `test_recursive_falls_back_to_sentences_then_words`: one paragraph of 400 tokens with sentences, size 64: chunks end at `. ` boundaries; one 400-token sentence without periods: chunks end at spaces.
  - `test_recursive_chunks_are_exact_slices_within_size`: `c.text == doc.text[c.start:c.end]`, `approx_tokens(c.text) <= size`, coverage of all non-whitespace characters.
  - `test_recursive_overlap_carries_trailing_pieces`: with overlap 16, each chunk after the first starts before the previous chunk's end, by at most `4 * 16` characters.
  - `test_recursive_hard_cuts_text_without_separators`: `"x" * 100_000`, size 64: finishes, every chunk at most 256 characters.
  - `test_recursive_is_fast_on_one_megabyte`: under 2 seconds.
- [ ] **Step 2: Run** the new tests. Expected: FAIL.
- [ ] **Step 3: Implement.** Separators in order `("\n\n", "\n", ". ", " ")`, then a hard character cut. Split a span at every occurrence of the first separator present, keeping each separator with the piece before it so pieces stay contiguous; recurse into pieces still over the limit with the remaining separators. Merge adjacent pieces greedily up to the limit. With overlap, a new chunk starts at the earliest trailing pieces of the previous chunk whose total length is at most `4 * overlap`. Build chunks with `_make_chunk`.
- [ ] **Step 4: Run** `.venv/Scripts/python -m pytest -q`. Expected: all pass.
- [ ] **Step 5: Commit** `feat: recursive chunker`.

### Task 4: Semantic chunker (injected embedder)

**Files:**
- Modify: `rag/chunkers.py`
- Test: `tests/test_semantic_chunker.py`

**Interfaces:**
- Produces: `Embed = Callable[[list[str]], numpy.ndarray]` (one row per input text).
- Produces: `chunk_semantic(doc: Document, *, embed: Embed, size: int = 500, percentile: float = 95.0) -> list[Chunk]`. Not in `LIVE_STRATEGIES` and not reachable through `chunk()`: it needs a model (spec, "Models in the lab"). P1c passes the fastembed embedder.

- [ ] **Step 1: Write the failing tests** with a fake embedder that maps each sentence to a one-hot vector by topic keyword ("cats" or "rockets"):
  - `test_semantic_splits_where_topic_changes`: four cat sentences then four rocket sentences, large size: exactly two chunks, the second starting at the first rocket sentence.
  - `test_semantic_respects_size`: one topic of 2000 tokens, size 128: every chunk within size (oversized segments re-split with `_split_spans`).
  - `test_semantic_keeps_fenced_code_in_one_unit`: a fenced block containing sentence-like lines is never split internally when it fits the size.
  - `test_semantic_single_sentence_and_empty`: one sentence gives one chunk; whitespace-only gives `[]`; the embedder is not called for an empty document.
  - `test_semantic_zero_vectors_do_not_crash`: an embedder returning all-zero rows gives chunks, no `nan` warnings turned into errors (treat zero-norm pairs as distance 0).
  - `test_semantic_chunks_are_exact_slices`: `c.text == doc.text[c.start:c.end]` and ordered spans.
- [ ] **Step 2: Run** `.venv/Scripts/python -m pytest tests/test_semantic_chunker.py -q`. Expected: FAIL.
- [ ] **Step 3: Implement.** Units: sentence spans split at blank lines, newlines and `[.!?]` followed by whitespace, with each fenced code block (FenceTracker) kept as one unit. Embed all unit texts in one call. Distance between neighbors is `1 - cosine`. Break after unit `i` when its distance to unit `i + 1` exceeds `numpy.percentile(distances, percentile)`. Segments over size go through `_split_spans`. Build chunks with `_make_chunk(..., strategy="semantic", ...)`.
- [ ] **Step 4: Run** `.venv/Scripts/python -m pytest -q`. Expected: all pass.
- [ ] **Step 5: Commit** `feat: semantic chunker with injectable embedder`.

### Task 5: Chunk statistics

**Files:**
- Create: `rag/chunk_stats.py`
- Test: `tests/test_chunk_stats.py`

**Interfaces:**
- Produces: `ChunkStats` (frozen dataclass): `count: int`, `tokens_min: int`, `tokens_median: float`, `tokens_max: int`, `coverage: float` (share of non-whitespace characters of `doc.text` inside at least one span, 0 to 1; 0.0 for an empty document), `overlap_ratio: float` (total span characters divided by covered characters; 1.0 means no overlap), `cross_section: int` (chunks whose span crosses a section boundary), `split_code_blocks: int | None` (fenced code blocks in `doc.text` not wholly inside one chunk's span, counted once each; `None` when `doc.report.loader != "markdown"`, because the PDF and HTML loaders keep no fences in the text, so a count of 0 would be false), `split_tables: int | None` (tables not wholly inside one chunk's span; a table is a run of at least two consecutive lines that start with `|` (markdown) or contain ` | ` (HTML loader rows); `None` for PDF, whose text has no table markup).
- Produces: `chunk_stats(doc: Document, chunks: list[Chunk]) -> ChunkStats`. Chunks with `start == -1` raise `ValueError` (stats need spans).

- [ ] **Step 1: Write the failing tests:**
  - `test_stats_for_heading_chunks_have_no_cross_section`: a three-section markdown doc chunked by `heading`: `cross_section == 0`, and `coverage` equals the share of non-whitespace characters that sit in section bodies (computed in the test from the sections), because heading lines are outside spans.
  - `test_fixed_chunks_cross_sections`: same doc, `fixed` with a size that spans two sections: `cross_section >= 1`, `coverage == 1.0`.
  - `test_split_code_block_counted_once`: a doc with one 300-token fenced block, `fixed` size 64: `split_code_blocks == 1`; `heading` with size 500: `0`.
  - `test_overlap_ratio`: `fixed` with overlap 0 gives 1.0; with overlap 8 gives more than 1.0.
  - `test_empty_document_stats`: zero chunks gives `count == 0`, sizes 0, `coverage == 0.0`, no exception.
  - `test_split_tables_markdown_and_html`: a markdown table of 40 rows and an HTML `<table>` of 40 rows, `fixed` size 32: `split_tables == 1` each; `heading` size 500: `0`; a PDF doc gives `None`.
  - `test_split_code_blocks_is_none_for_html_and_pdf`: an HTML doc with a `<pre>` block and a PDF doc give `split_code_blocks is None`.
  - `test_stats_reject_chunks_without_spans`.
- [ ] **Step 2: Run** `.venv/Scripts/python -m pytest tests/test_chunk_stats.py -q`. Expected: FAIL.
- [ ] **Step 3: Implement** with a coverage mask or sorted-interval merge over spans; fenced blocks found with `FenceTracker` over `doc.text` lines, as character spans.
- [ ] **Step 4: Run** `.venv/Scripts/python -m pytest -q`. Expected: all pass.
- [ ] **Step 5: Commit** `feat: chunk statistics`.

### Task 6: Ingest command options and comparison

**Files:**
- Modify: `rag/ingest.py`
- Modify: `tests/test_ingest.py`

**Interfaces:**
- Consumes: `chunk`, `LIVE_STRATEGIES` (Task 2), `chunk_stats` (Task 5).
- Produces: `python -m rag.ingest <file> [--strategy {heading,fixed,recursive}] [--size N] [--overlap N] [--compare]`. `--max-tokens` is replaced by `--size` (default 500). `--compare` prints one row per live strategy: strategy, chunks, tokens min/median/max, coverage, cross-section chunks, split code blocks, split tables (`n/a` when the stat is `None`). Invalid parameters print `error: <message>` to stderr and exit 2.

- [ ] **Step 1: Write the failing tests** in `tests/test_ingest.py`:
  - `test_cli_strategy_and_size`: `--strategy fixed --size 64 --overlap 8` on a markdown fixture prints `strategy: fixed` and a chunk count matching `chunk(doc, "fixed", size=64, overlap=8)`.
  - `test_cli_compare_lists_every_live_strategy`: output has one row starting with each name in `LIVE_STRATEGIES`.
  - `test_cli_invalid_parameters_exit_2`: `--size 8` returns 2 and writes `error:` to stderr.
  - Update the existing CLI report test from `--max-tokens` to `--size` if it uses the flag.
- [ ] **Step 2: Run** `.venv/Scripts/python -m pytest tests/test_ingest.py -q`. Expected: FAIL.
- [ ] **Step 3: Implement**; the single-strategy report adds `strategy:`, `coverage:`, `cross-section chunks:` and `split code blocks:` lines to the existing report.
- [ ] **Step 4: Run** `.venv/Scripts/python -m pytest -q`. Expected: all pass.
- [ ] **Step 5: Commit** `feat: ingest command compares chunking strategies`.

### Task 7: Real-document comparison, docs, deploy

**Files:**
- Modify: `README.md`, `docs/ARCHITECTURE.md`, `docs/TASKS.md`, `docs/DECISIONS.md`

- [ ] **Step 1: Run** `python -m rag.ingest <file> --compare` on the FastAPI CORS markdown (`data/raw/fastapi/docs/en/docs/tutorial/cors.md`, if present), a long FastAPI page with many code blocks, the arXiv PDF and the Wikipedia HTML used in P1a. Expected: every strategy runs; heading has 0 cross-section chunks on markdown; fixed and recursive split some code blocks. Any defect is fixed test-first before docs.
- [ ] **Step 2: Docs.**
  - README "How it works": chunking strategies and `--compare`, with one real comparison table.
  - ARCHITECTURE: chunking section (strategies, spans as code-point offsets with the UTF-16 note for the Lab, stats, semantic needs an embedder).
  - TASKS: tick "Benchmark memory and latency ..." (done in `docs/DEPLOYMENT.md`); mark "Chunking strategies" done for heading, fixed and recursive, with semantic waiting for the embedder in P1c.
  - DECISIONS: findings from Step 1 and the default parameters chosen.
- [ ] **Step 3: Run** `.venv/Scripts/python -m pytest -q`. Expected: all pass, digest unchanged.
- [ ] **Step 4: Commit** `docs: chunking strategies and comparison`, check `git rev-parse --show-toplevel`, push.
- [ ] **Step 5: Verify live:** Render shows the new commit live (dashboard Events), `/health` 200, one question streams with citations.
