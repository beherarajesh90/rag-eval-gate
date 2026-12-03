# P1a: Generic Document Loaders Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** One `Document` model with loaders for markdown, PDF and HTML, a chunker that works on any `Document`, and an `ingest` command that loads any supported file and reports what happened, without changing a single FastAPI chunk.

**Architecture:** Each loader turns raw input into a `Document`: normalized text plus ordered sections, each with heading path, anchor, character span and body offset. The existing heading-aware chunker is rewritten to consume a `Document`, so every later stage (chunking strategies, indexes, the Ingestion Lab) is format-independent. The HTML loader walks the DOM and builds sections and spans directly (no round trip through markdown, which would misread `#` prose, inner fences and unusual ids). Loaders never touch the network; URL fetching with SSRF checks belongs to the Lab plan.

**Tech Stack:** Python 3.12; new runtime dependencies `pypdf[crypto]` 7.2.0 (BSD-3-Clause; the `crypto` extra adds `cryptography`, Apache-2.0/BSD, needed to open AES-encrypted PDFs) and `beautifulsoup4` 4.15.0 (MIT); new dev dependency `reportlab` 5.1.3 (BSD) to generate PDF test fixtures.

**Spec:** `docs/superpowers/specs/2026-12-02-ingestion-lab-design.md` (D14), within `docs/superpowers/specs/2026-12-02-rag-eval-gate-design.md`. Decisions: D16 (FastAPI-only benchmark, generic loaders in P1), D2 (plain Python).

**Later P1 plans (not here):** P1b chunking strategies and chunk spans; P1c dense retrieval and RRF; P1d golden v0, metrics, ablation, CI. Images are a later loader on the same model.

## Global Constraints

- Work only inside the `rag-eval-gate` repo; run `git rev-parse --show-toplevel` before every commit or push.
- Plain Python pipeline (D2): no LangChain, LlamaIndex, unstructured or similar loader frameworks.
- Licenses: permissive only (MIT, BSD, Apache). No PyMuPDF (AGPL).
- FastAPI chunks stay byte-identical: 1193 chunks, digest `837d7f3ac48f95e356805b89a161492c0c0f8261056eb600c4ee87c7f6f316ad` (definition in Task 1). Live citation links depend on these ids, anchors and URLs.
- Loaders take bytes or text plus metadata and do no network I/O.
- Add new packages to `pyproject.toml` (`reportlab` under the `dev` extra) and regenerate `constraints.txt` with its documented command, `pip freeze --exclude-editable`, in a fresh venv with `.[dev]` installed. Do not pin by hand: transitive packages (pillow, soupsieve, typing-extensions, cffi) must be locked too.
- Keep `rag.loaders.pdf`, `rag.loaders.html` and `rag.loaders.registry` out of the chat startup import path (`backend.app`, `rag.pipeline`, `rag.bm25`): Render's 512 MB has a thin margin once the embedder lands.
- No code pushes before Task 8: pushes touching `rag/**` or `pyproject.toml` trigger a Render deploy of the live demo. Docs-only pushes are fine.
- Docs and commits in normal prose, with the session's commit trailers.

## Review Focus

1. A PDF with no text layer (scanned images): the loader returns a `Document` with empty text, no sections and a warning naming the likely cause; chunking yields no chunks; nothing raises. Test in Task 4.
2. A corrupt or encrypted PDF raises `LoadError` with a readable message, never a raw pypdf exception. Test in Task 4.
3. HTML without `<main>` or `<article>` falls back to `<body>`; HTML with no headings yields one section titled by `<title>`; `<script>`, `<style>` and `<noscript>` text never reaches `Document.text`. Tests in Task 5.
4. Non-UTF-8 input: markdown bytes that are not valid UTF-8 decode with replacement characters and a warning; HTML bytes honor the declared charset. Tests in Tasks 5 and 6.
5. `#` lines inside fenced code (Python comments, also in indented fences) never start sections, and a fence closes only on a fence of the same character at least as long as the opener (CommonMark). Tests in Task 2.
6. HTML page chrome is dropped but content survives: an `<article><header><h1>` title is kept; a page wrapped entirely in one `<form>` still yields its text. Tests in Task 6.
7. A PDF with only an owner password (permission restrictions, empty user password) loads; it does not raise. Test in Task 5.

---

### Task 1: FastAPI chunk digest guard

**Files:**
- Create: `tests/test_fastapi_snapshot.py`

**Interfaces:**
- Produces: `chunk_digest(chunks: Iterable[Chunk]) -> str` (in the test module): sha256 over one line per chunk, `json.dumps([id, project, source, list(heading_path), anchor, url, text], ensure_ascii=False) + "\n"`, UTF-8 encoded.

- [ ] **Step 1: Write the guard tests.**
  - `test_fastapi_rebuild_matches_p0_digest`: skip when `data/raw/fastapi/docs/en/docs` is missing; otherwise rebuild FastAPI chunks with the current builder and assert `len == 1193` and the digest equals the constant above.
  - `test_committed_fastapi_chunks_match_p0_digest`: needs no raw files, so it runs in CI and on fresh clones. Read `data/chunks.jsonl` and assert the same count and digest.
  - Both are characterization tests: they pass now and must keep passing after every later task.
- [ ] **Step 2: Prove they can fail.**
  - Temporarily change the `max_tokens` default in `rag/chunk.py` to 499 and run `pytest tests/test_fastapi_snapshot.py -v`. Expected: the rebuild test FAILS on the digest. Revert.
  - Temporarily edit one character of a chunk in `data/chunks.jsonl`. Expected: the committed-file test FAILS. Revert with `git checkout data/chunks.jsonl`.
- [ ] **Step 3: Run** `pytest tests/test_fastapi_snapshot.py -v`. Expected: PASS.
- [ ] **Step 4: Commit** `test: guard FastAPI chunks with a P0 digest`.

### Task 2: Document model and markdown loader

**Files:**
- Create: `rag/document.py`, `rag/loaders/__init__.py`, `rag/loaders/markdown.py`
- Test: `tests/test_markdown_loader.py`
- Modify: `rag/chunk.py` (heading, anchor and slug logic move to the loader; `slugify` stays importable from `rag.chunk`)

**Interfaces:**
- Produces in `rag/document.py` (frozen dataclasses):
  - `Section(heading_path: tuple[str, ...], anchor: str, level: int, start: int, end: int, body_start: int, page: int | None = None)`. `Document.text[start:end]` is the whole section; `text[body_start:end]` is its body (after the heading line, if the format has one). `level` is 0 for content before the first heading.
  - `LoadReport(loader: str, dropped: tuple[str, ...] = (), warnings: tuple[str, ...] = ())`
  - `Document(project: str, source: str, url: str, title: str, text: str, sections: tuple[Section, ...], report: LoadReport)`. Sections are ordered, non-overlapping and together cover `text`.
  - `class LoadError(ValueError)`: raised for input a loader cannot read.
- Produces in `rag/loaders/markdown.py`: `load_markdown(raw: str, *, project: str, source: str, url: str, repo_root: Path | None = None, strip_front_matter: bool = False) -> Document`.
  - Normalizes newlines to `\n`.
  - Resolves code includes when `repo_root` is set, by calling the existing `resolve_code_includes(text, repo_root)`.
  - Strips heading ids (`{ #id }` and `{#id}`) from heading lines in `text`.
  - Splits at `#`, `##`, `###` outside fences. Fences follow CommonMark: an opening run of 3 or more backticks or tildes closes only on a run of the same character at least as long. Explicit ids accept any characters except whitespace and `}` (dots included, for example `{#section-1.2}`). Anchors: explicit id, else `slugify`; repeats get `_1`, `_2`. Both changes must leave the FastAPI digest unchanged; if it moves, stop and investigate before continuing.
  - `title` is the first heading's text, else the source file stem.
  - `strip_front_matter` is Task 3.

- [ ] **Step 1: Write failing tests:**
  - `test_sections_cover_text_and_spans_start_at_heading_lines`: for `"intro\n# A\nx\n## B\ny\n"`, heading paths are `[(), ("A",), ("A", "B")]` and levels `[0, 1, 2]`. `text[s.start:s.end]` for B starts with `"## B"`, `text[s.body_start:s.end] == "y\n"`, and spans are contiguous from 0 to `len(text)`.
  - `test_both_heading_id_forms_are_anchors_and_stripped`: `"# T { #t-id }\n## U {#u-id}\n"` gives anchors `["t-id", "u-id"]`, heading paths without the id, and neither `"{#"` nor `"{ #"` in `doc.text`.
  - `test_hash_lines_inside_fences_do_not_split`: a top-level fence and an indented (4-space) fence, each containing `# comment` lines, produce no extra sections.
  - `test_crlf_and_lf_inputs_give_identical_documents`.
  - `test_repeated_headings_get_suffixed_anchors`: three `### Fixes` give `fixes`, `fixes_1`, `fixes_2`.
  - `test_longer_fence_contains_shorter_fence`: a ```` ```` ```` fence containing a ```` ``` ```` line and a `# not a heading` line gives one section.
  - `test_explicit_id_with_dot`: `## Part {#section-1.2}` gives anchor `section-1.2` and heading text `Part`.
- [ ] **Step 2: Run** `pytest tests/test_markdown_loader.py -v`. Expected: FAIL (module missing).
- [ ] **Step 3: Implement** `rag/document.py` and `load_markdown`.
- [ ] **Step 4: Run** `pytest tests/test_markdown_loader.py tests/test_chunk.py tests/test_fastapi_snapshot.py -v`. Expected: PASS.
- [ ] **Step 5: Commit** `feat: add Document model and markdown loader`.

### Task 3: Optional front matter stripping

**Files:**
- Modify: `rag/loaders/markdown.py`
- Test: `tests/test_markdown_loader.py`

**Interfaces:**
- Produces: with `strip_front_matter=True`, a leading YAML block (`---` on line 1 through the next line that is exactly `---`) is removed and `"front-matter"` is added to `report.dropped`. Off by default: 5 FastAPI pages have front matter that P0 indexed, and the digest must hold. Uploaded markdown (Task 6) turns it on.

- [ ] **Step 1: Write failing tests:**
  - `test_front_matter_removed_only_when_enabled`: `"---\ndescription: x\n---\n\n# T\nbody\n"` with the flag has text starting at `# T` and `"front-matter"` in `report.dropped`; without it the block stays.
  - `test_unclosed_front_matter_is_kept`: `"---\nno end\n# T\n"` with the flag keeps the text and adds a warning.
- [ ] **Step 2: Run** them. Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** `pytest tests/test_markdown_loader.py tests/test_fastapi_snapshot.py -v`. Expected: PASS.
- [ ] **Step 5: Commit** `feat: optional front matter stripping in markdown loader`.

### Task 4: Chunker consumes Document

**Files:**
- Modify: `rag/chunk.py`, `rag/build_chunks.py`, `tests/test_fastapi_snapshot.py` if the builder signature changes
- Test: `tests/test_chunk.py` (port existing tests to build input through `load_markdown`)

**Interfaces:**
- Consumes: `Document`, `Section.body_start`, `load_markdown`.
- Produces: `chunk_document(doc: Document, max_tokens: int = 500) -> list[Chunk]`. Same packing, header prefix (`heading_path[-1]`), id format `"{project}:{source}#{anchor}:{n}"` and URL rule (`f"{doc.url}#{anchor}"`, or `doc.url` when the anchor is empty) as today's `chunk_markdown`. The body of each section is `text[body_start:end]`. `chunk_markdown` is removed; `resolve_code_includes`, `approx_tokens` and `slugify` stay in `rag/chunk.py`.

- [ ] **Step 1: Port tests** in `tests/test_chunk.py` to a helper that calls `chunk_document(load_markdown(text, ...))`, and add `test_section_with_heading_only_yields_no_chunk` (`"# A\n# B\nbody\n"` gives one chunk, for B).
- [ ] **Step 2: Run** `pytest tests/test_chunk.py -v`. Expected: FAIL (`chunk_document` missing).
- [ ] **Step 3: Implement** `chunk_document`; switch `build_chunks` to `load_markdown` plus `chunk_document`.
- [ ] **Step 4: Run** `pytest -q`. Expected: all pass, including both digest tests (the rebuild test is not skipped locally: `data/raw/fastapi` exists).
- [ ] **Step 5: Commit** `refactor: chunk from Document; FastAPI chunks unchanged`.

### Task 5: PDF loader

**Files:**
- Create: `rag/loaders/pdf.py`, `tests/pdf_fixtures.py` (reportlab helpers)
- Test: `tests/test_pdf_loader.py`
- Modify: `pyproject.toml` (`pypdf[crypto]==7.2.0` runtime, `reportlab==5.1.3` dev), `constraints.txt` (regenerated)

**Interfaces:**
- Produces: `load_pdf(data: bytes, *, project: str, source: str, url: str) -> Document`.
  - One section per page, in order. `page` is 1-based, `anchor` is `f"page={n}"` (browsers open `file.pdf#page=n`), and `body_start == start` (no heading line in the text).
  - `heading_path` is the chain of PDF outline (bookmark) titles that covers the page, read from pypdf's `outline`; without an outline it is `(f"Page {n}",)`. `level` is the outline depth, or 1.
  - Repeated header and footer lines are removed: a first or last line that is identical (after collapsing digits, so "Page 3 of 9" matches) on at least half the pages, when there are 4 or more pages. Each removed pattern goes into `report.dropped` as `"header:<line>"` or `"footer:<line>"`.
  - Pages with no extractable text produce no section. If no page has text: empty `text`, no sections, warning `"no text layer: the PDF may be scanned images; OCR is not supported yet"`.
  - `title` comes from the PDF metadata title, else the first outline title, else the file stem.
  - An encrypted PDF is decrypted with an empty user password; owner-password-only files (permission restrictions) load normally. A PDF that still does not open, corrupt input, and any pypdf error (including `DependencyError`) raise `LoadError` with a readable message.

- [ ] **Step 1: Write fixture helpers** in `tests/pdf_fixtures.py`: `make_pdf(pages: list[list[str]], outline: list[tuple[str, int, int]] = (), header: str | None = None, footer: str | None = None, title: str | None = None) -> bytes` using reportlab (outline tuples are title, 1-based page, depth).
- [ ] **Step 2: Write failing tests:**
  - `test_one_section_per_page_with_page_anchors`
  - `test_outline_titles_become_heading_paths` (nested outline: chapter, then section)
  - `test_repeated_header_and_footer_removed_and_reported` (5 pages, footer `"Page N of 5"`)
  - `test_scanned_pdf_gives_empty_document_with_warning` (pages with no text)
  - `test_corrupt_pdf_raises_load_error` (`b"%PDF-1.4 garbage"`)
  - `test_user_password_pdf_raises_load_error` (reportlab encryption with a non-empty user password)
  - `test_owner_password_only_pdf_loads` (reportlab encryption with empty user password and an owner password). reportlab encrypts with RC4, so this does not exercise AES; the `crypto` extra covers AES, and `DependencyError` maps to `LoadError` as a backstop.
  - `test_pdf_document_chunks` (`chunk_document(load_pdf(...))` gives chunks whose URLs end in `#page=N`)
- [ ] **Step 3: Run** `pytest tests/test_pdf_loader.py -v`. Expected: FAIL (module missing).
- [ ] **Step 4: Implement** `load_pdf`; add the dependencies and pins.
- [ ] **Step 5: Run** `pytest -q`. Expected: PASS.
- [ ] **Step 6: Commit** `feat: PDF loader with page anchors, outline headings and header/footer removal`.

### Task 6: HTML loader

**Files:**
- Create: `rag/loaders/html.py`
- Test: `tests/test_html_loader.py`
- Modify: `pyproject.toml` (`beautifulsoup4==4.15.0`), `constraints.txt` (regenerated)

**Interfaces:**
- Produces: `load_html(data: bytes, *, project: str, source: str, url: str) -> Document`.
  - Parse with BeautifulSoup and the standard library `html.parser`, from bytes, so the declared charset is honored.
  - Choose the main content first: the first `<main>`, else the element with `role="main"`, else the largest `<article>` by text length, else `<body>`. Page chrome outside it (site header, footer, sidebars) falls away with that choice.
  - Inside the main content, remove only non-content elements: `script`, `style`, `noscript`, `template`, `svg`, `nav`, and elements with `role="navigation"` or `role="search"`. Keep `header`, `footer` and `form` (an `<article><header><h1>` holds the title; some sites wrap the whole body in one `<form>`). Report removal counts in `report.dropped`, for example `"nav:2"`.
  - Walk the main content in document order and write `Document.text` directly, recording a section boundary at every `h1`–`h3`: heading text on its own line (`body_start` after it), the element's `id` as the anchor (taken verbatim), else `slugify` of the text, with `_1`, `_2` for repeats. `h4`–`h6` stay inside the body as plain lines. `<pre>` keeps its text verbatim between blank lines; `li` becomes `- ` lines; table rows become `cell | cell` lines; other block elements become paragraphs.
  - `title` is `<title>`, else the first `h1`, else the source stem. No headings at all gives one level-0 section.

- [ ] **Step 1: Write failing tests:**
  - `test_main_content_only` (nav, footer, aside and script text absent; main text present)
  - `test_falls_back_to_largest_article_then_body`
  - `test_heading_ids_become_anchors` (`<h2 id="install">Install</h2>` gives anchor `install`; without an id, the slug)
  - `test_pre_block_with_hash_lines_stays_one_section`
  - `test_lists_and_tables_become_text_lines`
  - `test_declared_charset_is_honored` (`<meta charset="windows-1252">` bytes containing `0x93`/`0x94` decode to curly quotes)
  - `test_no_headings_gives_single_section_titled_by_title_tag`
  - `test_article_header_title_survives` (`<article><header><h1>Title</h1></header><p>x</p></article>`)
  - `test_page_wrapped_in_form_keeps_text`
  - `test_hash_leading_paragraph_is_not_a_heading` (`<p># of users</p>`)
  - `test_pre_with_backtick_fence_line_keeps_following_headings` (a `<pre>` containing ```` ``` ```` followed by an `<h2>`)
  - `test_heading_id_with_dot_is_used_verbatim` (`<h2 id="module-os.path">`)
- [ ] **Step 2: Run** `pytest tests/test_html_loader.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement**; add dependency and pins.
- [ ] **Step 4: Run** `pytest -q`. Expected: PASS.
- [ ] **Step 5: Commit** `feat: HTML loader with main-content extraction`.

### Task 7: Loader dispatch and `ingest` command

**Files:**
- Create: `rag/loaders/registry.py`, `rag/ingest.py`
- Test: `tests/test_ingest.py`

**Interfaces:**
- Produces in `rag/loaders/registry.py`:
  - `SUPPORTED = {".md": "markdown", ".markdown": "markdown", ".pdf": "pdf", ".html": "html", ".htm": "html"}`
  - `load_bytes(data: bytes, filename: str, *, project: str = "upload", url: str = "") -> Document`. Dispatches by suffix, case-insensitive. Markdown bytes decode as UTF-8 with `errors="replace"`, adding warning `"invalid UTF-8 replaced"` when any replacement happened, and use `strip_front_matter=True`. An unknown suffix raises `LoadError` listing the supported types. The Lab reuses this for uploads.
- Produces in `rag/ingest.py`: `python -m rag.ingest <file> [--max-tokens N]`. Loads the file, chunks it with `chunk_document`, and prints:
  - the loader, title, section count and chunk count;
  - chunk size min, median and max in approximate tokens;
  - dropped items and warnings;
  - the first three section heading paths.

  Returns exit code 1 with the `LoadError` message on unreadable input.

- [ ] **Step 1: Write failing tests:**
  - `test_dispatch_by_suffix` (one case per format, upper-case suffix included)
  - `test_unknown_suffix_lists_supported_types`
  - `test_invalid_utf8_markdown_is_replaced_with_warning`
  - `test_ingest_cli_prints_report` (run `main([path])` on a temp markdown file; capture stdout)
  - `test_ingest_cli_exit_code_on_corrupt_pdf`
- [ ] **Step 2: Run** `pytest tests/test_ingest.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** `pytest -q`. Expected: PASS.
- [ ] **Step 5: Commit** `feat: loader dispatch and ingest command`.

### Task 8: Real-document check, docs, deploy

**Files:**
- Modify: `README.md` (How it works: loaders and `python -m rag.ingest`), `docs/ARCHITECTURE.md` (Document model and loaders), `docs/TASKS.md` (tick "Loader interface with markdown, PDF and HTML adapters"), `docs/DECISIONS.md` (findings)

- [ ] **Step 1: Run `rag.ingest` on real inputs** kept in the session scratchpad, never committed:
  - an openly licensed PDF with an outline, such as an arXiv paper under CC BY;
  - a PDF without an outline;
  - one saved FastAPI docs page (`curl -sL https://fastapi.tiangolo.com/tutorial/cors/ -o cors.html`);
  - one saved Wikipedia article.

  Expected: each report shows sensible sections, a chunk count above zero, and no navigation or footer text in the first chunks. Record surprises, such as two-column PDF text order or missing heading ids, as findings in `docs/DECISIONS.md`. Defects become follow-up fixes with a failing test first.
- [ ] **Step 2: Update docs.**
- [ ] **Step 3: Run** `pytest -q`. Expected: PASS.
- [ ] **Step 4: Rebuild the image dependencies check.** `pip install -c constraints.txt -e ".[dev]"` in a fresh venv succeeds (the Dockerfile installs with the same constraints).
- [ ] **Step 5: Commit** `docs: document loaders and ingest command`, then push. Render redeploys: the `rag/**` and `pyproject.toml` changes trigger it, while `data/chunks.jsonl` is unchanged.
- [ ] **Step 6: Verify live:**
  - `/health` returns 200.
  - One question on the live site streams an answer with citations.
  - Read the service memory in the Render dashboard metrics (ask the owner if it is not reachable from here) and record it in `docs/DEPLOYMENT.md`; it should not have grown, since the loaders are not imported at startup.

  Expected: behavior unchanged from P0.
