# P1a: Document Loader Interface and Three-Project Corpus Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Put every source behind one `Document` model (the loader interface from D14), refactor the FastAPI markdown path onto it without changing a single chunk, and add the Pydantic and Starlette docs to the live corpus.

**Architecture:** A loader turns raw input into a `Document`: normalized text plus ordered sections with heading path, anchor and character span. The existing heading-aware chunker is rewritten to consume a `Document`. A `SourceSpec` registry describes each docs project (repo, pinned commit, docs folder, exclusions, site URL), and `fetch_docs` and `build_chunks` loop over it. A BM25 `project` filter keeps the existing FastAPI smoke checks meaningful in the mixed corpus.

**Tech Stack:** Python 3.12, bm25s 0.3.17 (`weight_mask` supported), pytest. No new dependencies.

**Spec:** `docs/superpowers/specs/2026-12-02-rag-eval-gate-design.md` and `docs/superpowers/specs/2026-12-02-ingestion-lab-design.md` (D14). Findings this plan builds on: `docs/DECISIONS.md` ("Task 2 ingestion findings", "P1 corpus inspection: Pydantic and Starlette").

**Later P1 plans (not here):** P1b chunking strategies and chunk spans; P1c dense retrieval, RRF, project filter in the API and UI; P1d golden v0, metrics, ablation, CI; a small plan for PDF and HTML loaders.

## Global Constraints

- Work only inside the `rag-eval-gate` repo; run `git rev-parse --show-toplevel` before every commit or push.
- Plain Python pipeline (D2): no LangChain or LlamaIndex loaders or splitters.
- FastAPI chunks must stay byte-identical: 1193 chunks, digest `837d7f3ac48f95e356805b89a161492c0c0f8261056eb600c4ee87c7f6f316ad` (definition in Task 1). Live citation links depend on these ids, anchors and URLs.
- Pinned sources:
  - FastAPI `7249dc22a18a6292dc784876fd2d9853cead2cf7`, docs `docs/en/docs`, excludes `release-notes.md` and `reference/`, site `https://fastapi.tiangolo.com/`, code includes resolved (paths relative to `docs/en`).
  - Pydantic tag `v2.14.4` = commit `1642a816171707dd8c58da6fff8061a59348402c`, docs `docs`, exclude `api/`, site `https://pydantic.dev/docs/validation/latest/`.
  - Starlette tag `1.10.0` = commit `8aa828ceaff764a2e57932fb42fdf105a47c4c83`, docs `docs`, no excludes, site `https://starlette.dev/`.
- Sparse checkouts list directories only (cone mode rejects files); Pydantic's full checkout fails on Windows with "Filename too long", so fetch `docs` only.
- Pydantic placeholders become `[generated content omitted: <name>]`, only for whole-line `{{ name }}` outside fenced code, and only for sources that enable it. FastAPI has 15 lines with `{{` (Jinja in templates docs) that must stay untouched.
- New dependencies: none.
- Docs and commits in normal prose; commit trailers as in the session's attribution reminder.

## Review Focus

1. `{{ ... }}` inside fenced code, or in FastAPI's Jinja examples, must never be replaced. Test in Task 3.
2. `#` lines inside fenced code (Python comments, including indented fences inside admonitions, 258 in Pydantic) must not start sections. Test in Task 2.
3. A page that is empty after placeholder replacement (Pydantic `concepts/pydantic_settings.md` keeps a title and one paragraph, so check the real result) must not produce an empty chunk; a page with no body produces no chunks. Test in Task 4.
4. Both heading id forms, `{ #id }` (FastAPI) and `{#id}` (Pydantic), are recognized and stripped from heading text and from `Document.text`. Test in Task 2.
5. CRLF input yields the same document as LF input, so spans are stable across platforms. Test in Task 2.

---

### Task 1: FastAPI chunk digest guard

**Files:**
- Create: `tests/test_fastapi_snapshot.py`

**Interfaces:**
- Produces: `chunk_digest(chunks: Iterable[Chunk]) -> str` (in the test module): sha256 over one line per chunk, `json.dumps([id, project, source, list(heading_path), anchor, url, text], ensure_ascii=False) + "\n"`, UTF-8 encoded.

- [ ] **Step 1: Write the guard tests.**
  - `test_fastapi_rebuild_matches_p0_digest`: skip when `data/raw/fastapi/docs/en/docs` is missing; otherwise rebuild FastAPI chunks with the current builder and assert `len == 1193` and the digest equals the constant above.
  - `test_committed_fastapi_chunks_match_p0_digest`: needs no raw files, so it runs in CI and on fresh clones. Read `data/chunks.jsonl`, keep `project == "fastapi"`, and assert the same count and digest. It catches a corpus regenerated with a changed builder.
  - Both are characterization tests: they pass now and must keep passing after every later task.
- [ ] **Step 2: Prove they can fail.**
  - Temporarily change the `max_tokens` default in `rag/chunk.py` to 499 and run `pytest tests/test_fastapi_snapshot.py -v`. Expected: the rebuild test FAILS on the digest. Revert.
  - Temporarily edit one character of a FastAPI chunk in `data/chunks.jsonl`. Expected: the committed-file test FAILS. Revert with `git checkout data/chunks.jsonl`.
- [ ] **Step 3: Run.** `pytest tests/test_fastapi_snapshot.py -v`. Expected: PASS.
- [ ] **Step 4: Commit** `test: guard FastAPI chunks with a P0 digest`.

### Task 2: Document model and markdown loader

**Files:**
- Create: `rag/document.py`, `rag/loaders/__init__.py`, `rag/loaders/markdown.py`
- Test: `tests/test_markdown_loader.py`
- Modify: `rag/chunk.py` (move heading, anchor and slug logic out; keep `slugify` importable from `rag.chunk` for existing tests)

**Interfaces:**
- Produces in `rag/document.py` (all frozen dataclasses):
  - `Section(heading_path: tuple[str, ...], anchor: str, level: int, start: int, end: int, page: int | None = None)`. `level` 0 for the preamble before the first heading. `Document.text[start:end]` is the section including its heading line.
  - `LoadReport(loader: str, dropped: tuple[str, ...] = (), warnings: tuple[str, ...] = ())`
  - `Document(project: str, source: str, url: str, title: str, text: str, sections: tuple[Section, ...], report: LoadReport)`. Sections are ordered, non-overlapping, and together cover `text`.
- Produces in `rag/loaders/markdown.py`: `load_markdown(raw: str, *, project: str, source: str, page_url: str, repo_root: Path | None = None, placeholders: bool = False) -> Document`. Normalizes newlines to `\n`; resolves code includes when `repo_root` is set, by calling the existing `resolve_code_includes(text, repo_root)` (it adds `docs/en` itself); replaces placeholders when `placeholders` is set (Task 3); strips heading ids from heading lines; splits at `#`, `##`, `###` outside fences; anchors as today (explicit id, else `slugify`, repeats get `_1`, `_2`). `title` is the first heading's text, else the source file stem.

- [ ] **Step 1: Write failing tests:**
  - `test_sections_cover_text_and_spans_start_at_heading_lines`: for `"intro\n# A\nx\n## B\ny\n"`, sections are `[(), ("A",), ("A", "B")]`, levels `[0, 1, 2]`, `text[s.start:s.end]` for B starts with `"## B"`, spans are contiguous from 0 to `len(text)`.
  - `test_both_heading_id_forms_are_anchors_and_stripped`: `"# T { #t-id }\n## U {#u-id}\n"` gives anchors `["t-id", "u-id"]`, heading paths without the id, and `"{#" not in doc.text and "{ #" not in doc.text`.
  - `test_hash_lines_inside_fences_do_not_split`: a ```` ``` ```` fence and an indented (4-space) fence each containing `# comment` lines produce no extra sections.
  - `test_crlf_and_lf_inputs_give_identical_documents`.
  - `test_repeated_headings_get_suffixed_anchors`: three `### Fixes` give `fixes`, `fixes_1`, `fixes_2`.
- [ ] **Step 2: Run** `pytest tests/test_markdown_loader.py -v`. Expected: FAIL (module missing).
- [ ] **Step 3: Implement** `rag/document.py` and `load_markdown`.
- [ ] **Step 4: Run** `pytest tests/test_markdown_loader.py tests/test_chunk.py tests/test_fastapi_snapshot.py -v`. Expected: PASS.
- [ ] **Step 5: Commit** `feat: add Document model and markdown loader`.

### Task 3: Placeholders and front matter (Pydantic)

**Files:**
- Modify: `rag/loaders/markdown.py`
- Test: `tests/test_markdown_loader.py`

**Interfaces:**
- Consumes: `load_markdown(..., placeholders=True)` from Task 2.
- Produces: each whole-line `{{ name }}` outside fences becomes `[generated content omitted: name]`; `name` is appended to `LoadReport.dropped` as `"placeholder:name"`. With `placeholders=True`, a leading YAML front matter block (`---` on line 1 up to the next `---` line) is removed and reported as `"front-matter"` (4 Pydantic pages have one). FastAPI also has 5 pages with front matter that P0 indexed; leave them alone (flag off) so the digest holds. Stripping them is a deliberate later change that updates the digest.

- [ ] **Step 1: Write failing tests:**
  - `test_placeholder_line_replaced_and_reported`: `"# T\n\n{{ conversion_table_all }}\n"` gives text containing `[generated content omitted: conversion_table_all]` and `report.dropped == ("placeholder:conversion_table_all",)`.
  - `test_braces_inside_fences_and_inline_are_kept`: a fenced block with `{{ url_for('static') }}` and a prose line `Use {{ version }} here.` stay unchanged.
  - `test_placeholders_off_by_default`: same input as the first test with default arguments keeps `{{ conversion_table_all }}`.
  - `test_front_matter_removed_only_when_enabled`: `"---\ndescription: x\n---\n\n# T\nbody\n"` with `placeholders=True` has text starting at `# T` and `"front-matter" in report.dropped`; with the default it keeps the block.
- [ ] **Step 2: Run** the four tests. Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** `pytest tests/test_markdown_loader.py tests/test_fastapi_snapshot.py -v`. Expected: PASS.
- [ ] **Step 5: Commit** `feat: replace docs-hook placeholders and front matter`.

### Task 4: Chunker consumes Document

**Files:**
- Modify: `rag/chunk.py`, `rag/build_chunks.py`
- Test: `tests/test_chunk.py` (port existing tests to build input through `load_markdown`)

**Interfaces:**
- Consumes: `Document`, `load_markdown`.
- Produces: `chunk_document(doc: Document, max_tokens: int = 500) -> list[Chunk]`, same packing, header prefix, id format `"{project}:{source}#{anchor}:{n}"` and URL rule as today's `chunk_markdown`. Section body is the section text minus its heading line. `chunk_markdown` is removed; `resolve_code_includes`, `approx_tokens` and `slugify` stay in `rag/chunk.py` (or are re-exported there).

- [ ] **Step 1: Port tests** in `tests/test_chunk.py` to a helper that calls `chunk_document(load_markdown(text, ...))`, and add `test_section_with_heading_only_yields_no_chunk` (`"# A\n# B\nbody\n"` gives one chunk, for B).
- [ ] **Step 2: Run** `pytest tests/test_chunk.py -v`. Expected: FAIL (`chunk_document` missing).
- [ ] **Step 3: Implement** `chunk_document`; switch `build_chunks` to `load_markdown` plus `chunk_document`.
- [ ] **Step 4: Run** `pytest -q`. Expected: all pass, including `test_fastapi_rebuild_matches_p0_digest` (not skipped: `data/raw/fastapi` exists locally).
- [ ] **Step 5: Commit** `refactor: chunk from Document; FastAPI chunks unchanged`.

### Task 5: Source registry and multi-project fetch

**Files:**
- Create: `rag/sources.py`
- Modify: `rag/fetch_docs.py`, `rag/build_chunks.py`, `tests/test_fastapi_snapshot.py` (call the new `build_chunks` signature)
- Test: `tests/test_sources.py`, `tests/test_fetch_docs.py`, `tests/test_build_chunks.py`

**Interfaces:**
- Produces in `rag/sources.py`:
  - `SourceSpec(project: str, repo_url: str, commit: str, sparse_dirs: tuple[str, ...], docs_dir: str, exclude: tuple[str, ...], site_url: str, resolve_includes: bool = False, placeholders: bool = False)`. When `resolve_includes` is set, `build_chunks` passes the checkout root as `repo_root` to `load_markdown`.
  - `SOURCES: dict[str, SourceSpec]` with `fastapi`, `pydantic`, `starlette` (values from Global Constraints; FastAPI `sparse_dirs=("docs/en", "docs_src")`, `resolve_includes=True`; Pydantic `sparse_dirs=("docs",)`, `placeholders=True`; Starlette `sparse_dirs=("docs",)`).
  - `page_url(spec: SourceSpec, source: str) -> str`: strips `docs_dir + "/"`; `index.md` maps to the site root, `x/index.md` to `x/`, `x.md` to `x/`. Same rule as today's `page_url_for`.
- Produces in `rag/fetch_docs.py`: `fetch_source(spec: SourceSpec, dest: Path) -> Path` (sparse, blobless, detached at `spec.commit`) and `select_markdown_files(repo_root: Path, spec: SourceSpec) -> list[Path]`. CLI: `python -m rag.fetch_docs [project ...]`, default all, into `data/raw/<project>`.
- Produces in `rag/build_chunks.py`: `build_chunks(raw_root: Path, specs: Iterable[SourceSpec]) -> list[Chunk]` reading `raw_root/<project>`; CLI writes all projects to `data/chunks.jsonl`, FastAPI first, then Pydantic, then Starlette.

- [ ] **Step 1: Write failing tests:**
  - `test_page_url_rules_per_project`: FastAPI `docs/en/docs/tutorial/cors.md` gives `https://fastapi.tiangolo.com/tutorial/cors/`; Pydantic `docs/concepts/models.md` gives `https://pydantic.dev/docs/validation/latest/concepts/models/`; Starlette `docs/middleware.md` gives `https://starlette.dev/middleware/`; `docs/index.md` gives the Starlette site root.
  - `test_select_markdown_files_applies_spec_excludes` (fake tree: Pydantic `api/` excluded; FastAPI `reference/` and `release-notes.md` excluded; translations outside `docs_dir` never included).
  - `test_build_chunks_orders_projects_and_skips_missing_raw_dir_with_error`: a missing `raw_root/<project>` raises `FileNotFoundError` naming the project (no silent partial corpus).
  - Keep the existing fetch test pattern (it mocks `_git`); assert `sparse-checkout set` receives only `spec.sparse_dirs`.
- [ ] **Step 2: Run** the new tests. Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** `pytest -q`. Expected: PASS, FastAPI digest unchanged.
- [ ] **Step 5: Commit** `feat: source registry with pinned Pydantic and Starlette docs`.

### Task 6: Build the three-project corpus and filter BM25 by project

**Files:**
- Modify: `rag/bm25.py`, `tests/test_bm25.py`, `tests/test_retrieval_smoke.py`
- Regenerate: `data/chunks.jsonl`
- Create: `data/LICENSE-pydantic.txt` (MIT), `data/LICENSE-starlette.txt` (BSD 3-Clause), copied verbatim from the pinned commits
- Modify: `data/SOURCES.md`

**Interfaces:**
- Produces: `BM25Index.search(query: str, k: int, project: str | None = None) -> list[Hit]`. With `project`, only that project's chunks are scored (bm25s `weight_mask`), ranks are 1-based within the filtered list, and up to `k` hits are returned. P1c exposes this in the API.

- [ ] **Step 1: Write failing tests:**
  - `test_search_with_project_returns_only_that_project` and `test_search_with_unknown_project_returns_empty` in `tests/test_bm25.py` (small in-memory index with two projects).
  - In `tests/test_retrieval_smoke.py`: pass `project="fastapi"` to the existing cases; add Pydantic cases (`"How do I define a field validator?"` relevant `docs/concepts/validators.md`; `"How do I serialize a model to JSON?"` relevant `docs/concepts/serialization.md`) and Starlette cases (`"How do I add CORS middleware?"` relevant `docs/middleware.md`; `"How do I write a WebSocket endpoint?"` relevant `docs/websockets.md`), each filtered by its project. Relevance was judged from page titles only; confirm each by reading the page before relying on it, and widen the relevant set if a second page genuinely answers it.
- [ ] **Step 2: Run** `pytest tests/test_bm25.py tests/test_retrieval_smoke.py -v`. Expected: FAIL (`project` argument unknown; new cases fail against the FastAPI-only corpus).
- [ ] **Step 3: Implement** the filter; run `python -m rag.fetch_docs` then `python -m rag.build_chunks`; add licenses and update `data/SOURCES.md` (project, repo, tag, commit, license, exclusions, placeholder rule).
- [ ] **Step 4: Verify the corpus.**
  - `pytest -q`. Expected: all pass, FastAPI digest unchanged.
  - Print chunk counts per project and the size of `data/chunks.jsonl`; record them in the commit message. Expected: FastAPI 1193; Pydantic and Starlette non-zero; no chunk with empty text.
  - URL spot check: request 10 random Pydantic and 10 random Starlette chunk URLs (page part only, `curl -sL -o /dev/null -w "%{http_code}"`). Expected: all 200.
  - Anchor check, targeted: confirm the chunk anchor appears as an `id="..."` in the page HTML for these cases:
    - (a) five explicit-id headings from Pydantic `errors/usage_errors.md`;
    - (b) Pydantic headings with backticks or underscores (`` `RootModel` and custom root types ``, ``Defining a custom `__init__()` ``);
    - (c) any heading repeated within one page in either project;
    - (d) five random Starlette headings.

    Pydantic's site is now built with Astro (Starlight), not mkdocs. Its slug rule (github-slugger) differs from Python-Markdown on runs of spaces or punctuation and on repeat suffixes (`-1` versus `_1`). Already checked on 2026-12-03 while writing this plan: explicit ids, backticks and underscores match. If any case differs, add a per-`SourceSpec` slug rule (`slug_style: "python-markdown" | "github"`) with a test, rather than patching anchors by hand.
- [ ] **Step 5: Commit** `feat: index Pydantic and Starlette docs; BM25 project filter`.

### Task 7: Product copy for three projects

**Files:**
- Modify: `rag/generate.py`, `tests/test_generate.py`, `backend/app.py`, `frontend/src/app/layout.tsx`, `frontend/src/app/page.tsx`, `README.md`, `rag/types.py` (url comment), docstrings that say "FastAPI docs" in `rag/chunk.py` and `rag/fetch_docs.py`

**Interfaces:**
- Produces: `ABSTAIN_TEXT = "I can't answer that from the FastAPI, Pydantic and Starlette docs I have."`; system prompt names all three projects; frontend title and heading "Ask the FastAPI, Pydantic and Starlette docs"; one Pydantic and one Starlette example question added to the example buttons.

- [ ] **Step 1: Write failing test** `test_system_prompt_names_all_three_projects` in `tests/test_generate.py`.
- [ ] **Step 2: Run it.** Expected: FAIL.
- [ ] **Step 3: Implement** the copy changes; update README "Status" and "How it works" (three projects, pinned versions, link to `data/SOURCES.md`).
- [ ] **Step 4: Run** `pytest -q` and, in `frontend/`, `npm test`, `npm run lint`, `npx tsc --noEmit`, `npm run build`. Expected: all pass.
- [ ] **Step 5: Commit** `feat: answer over FastAPI, Pydantic and Starlette`.

### Task 8: Deploy and verify live

**Files:**
- Modify: `docs/TASKS.md` (tick "Add Pydantic and Starlette docs" and "Loader interface" for markdown only; PDF and HTML stay open), `docs/DEPLOYMENT.md` (memory after deploy)

- [ ] **Step 1: Push** to `master` (Render auto-deploys the backend).
- [ ] **Step 2: Wait for the deploy**, then `curl` `/health`. Expected: 200.
- [ ] **Step 3: Read memory** for the new deploy in the Render dashboard metrics (ask the owner if the dashboard is not reachable from here). Expected: well under 512 MB; record the number in `docs/DEPLOYMENT.md`.
- [ ] **Step 4: Redeploy the frontend:** in `frontend/`, `npx vercel deploy --prod --scope rajesh-neyyalas-projects`.
- [ ] **Step 5: Browser check** on the live site: one FastAPI, one Pydantic and one Starlette question each stream an answer whose citations link to the right site; an off-topic question returns `ABSTAIN_TEXT`.
- [ ] **Step 6: Commit** the doc updates `docs: record P1a deploy`, and push.
