# P1d: Golden Set v0 and Retrieval Metrics Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A reviewed golden set of FastAPI questions with section-level gold, deterministic retrieval metrics with bootstrap confidence intervals, a chunking ablation, and a retrieval gate that runs on every pull request.

**Architecture:** Golden items live in versioned JSONL under `evals/golden/v0/`. A retrieval runner scores any retriever (anything with `search(query, k, project=None) -> list[Hit]`) against the gold, using span overlap for chunks with spans and (source, anchor) equality for the committed heading chunks. Metrics are per question, so the same numbers feed bootstrap intervals, the paired-bootstrap gate against a committed baseline, and the ablation table. The store is not touched: Qdrant and the embedding bake-off are P1e (D17).

**Tech Stack:** Python 3.12, numpy, the existing `rag` package (BM25Index, DenseIndex, HybridRetriever, chunkers, loaders), fastembed, pytest, GitHub Actions.

**Spec:** `docs/superpowers/specs/2026-12-02-rag-eval-gate-design.md` (golden set, metrics, CI gate) and `docs/EVAL_STRATEGY.md`, with `docs/superpowers/specs/2026-12-03-vector-store-and-embeddings-design.md` (D17) for what P1e takes over. Decisions D5, D7, D8, D12, D16, D17 in `docs/DECISIONS.md`.

## Global Constraints

- Gold labels are section-level: `(source, anchor)` pairs from the pinned FastAPI corpus (D5, D16).
- Every golden item records `label_origin`: `llm_drafted`, `llm_reviewed`, `llm_corrected`, `human_reviewed`, `human_corrected` or `human_written`, plus `reviewed_by`. For v0 the owner delegated the review (2026-12-03, amending D12 for retrieval labels): a fresh-context reviewer agent on the most capable model reviews every item with the pooled candidates, and published numbers say "drafted and reviewed by Claude models, not by a human". The review tool stays for a later human pass.
- Drafts are written by Claude (this session's model). The P2 judge must come from a different model family; record that constraint in the ledger, it is not enforced here.
- The five questions in `tests/test_retrieval_smoke.py` and close paraphrases of them are dev-only (`docs/EVAL_STRATEGY.md`, "Dev-only questions").
- Never tune on the test split. Models and chunking are compared on dev; test is run for the served configuration only.
- The retrieval check needs no network secrets and no LLM, so pull requests from forks run it (spec item 8, D17).
- Gate rule (D7): fail only when a metric drops by more than its threshold AND the paired-bootstrap 95% interval of the drop excludes 0, against the committed baseline. The baseline changes only through an explicit commit.
- Bootstrap: 2,000 resamples, 95% percentile intervals, fixed seed 0, so reruns give identical numbers.
- `reference_answer` (in `docs/EVAL_STRATEGY.md`'s record) is added in P2 with the generation metrics; v0 carries retrieval labels only.
- Out of scope here (record in TASKS): closed-book row and generation metrics (P2), rerank rows and the hash-keyed artifact (P1e, replaced by the Qdrant collection), the store and model bake-off (P1e).
- No pushes until Task 8. Pushes touching `rag/**`, `backend/**`, `data/**`, `pyproject.toml`, `constraints.txt` or `Dockerfile` redeploy Render; this plan should not need to touch the live path.

## Review Focus

1. A gold `(source, anchor)` that no longer exists in the corpus (docs bump, loader change): golden validation fails with the item id and the missing anchor, never a silent zero score. Test in Task 1.
2. Several retrieved chunks from the same gold section: counted once for nDCG and all-gold-found; MRR uses the first. Test in Task 3.
3. The review tool interrupted (Ctrl-C or a crash) halfway: every decision made so far is on disk, the file is never half-written, and rerunning resumes at the first unreviewed item. Test in Task 2.
4. Unanswerable items (no gold): excluded from recall, MRR and nDCG without division by zero, and counted separately. Test in Task 3.
5. A dev-only smoke question, or a gold page shared across splits, ending up in test: the split check fails. Test in Task 1.

---

### Task 1: Golden item schema, validation and split

**Files:**
- Create: `evals/__init__.py`, `evals/golden/__init__.py`, `evals/golden/schema.py`
- Test: `tests/test_golden_schema.py`

**Interfaces:**
- Produces:
  - `GoldRef(source: str, anchor: str)` (frozen dataclass).
  - `GoldenItem` (frozen dataclass): `id: str`, `category: str` (`single-hop`, `multi-hop`, `unanswerable`), `question: str`, `gold: tuple[GoldRef, ...]` (empty only for unanswerable), `phrasing: str` (`doc` or `paraphrase`), `split: str` (`dev` or `test`), `label_origin: str`, `drafted_by: str`, `reviewed_by: str = ""`, `review_note: str = ""`, `status: str = "draft"` (`draft`, `accepted`, `rejected`), `docs_version: str` (the pinned `FASTAPI_SHA`).
  - `read_items(path: Path) -> list[GoldenItem]`, `write_items(items, path: Path) -> None` (atomic: write a temp file in the same directory, then `os.replace`; UTF-8, `\n` newlines, one JSON object per line, keys in field order).
  - `validate(items, sections: set[tuple[str, str]]) -> list[str]`: returns problems, each naming the item id. Checks: unique ids; known category, phrasing, split, label_origin, status; single-hop has 1 or more gold sections, any of which answers the question (FastAPI's tutorial and advanced pages overlap, as the P1c spot check showed); multi-hop has at least 2 different sections from at least 2 pages, all of which are needed; unanswerable none; every gold pair is in `sections`.
  - `assign_split(primary_source: str) -> str`: `dev` or `test` from the first byte of `sha256(primary_source)` (even = dev), so a page never straddles splits.
  - `split_problems(items, dev_only: list[str]) -> list[str]`: a test item whose question is in `dev_only` (case- and whitespace-insensitive), or two items sharing a gold source but on different splits.
  - `corpus_sections(chunks: list[Chunk]) -> set[tuple[str, str]]`.

- [ ] **Step 1: Write failing tests**: round trip of `write_items` / `read_items`; `validate` reports a missing anchor with the item id (`"q007: unknown gold docs/en/docs/tutorial/cors.md#nope"`), a multi-hop whose two golds are the same section, a multi-hop whose golds are on one page, a single-hop with 3 golds passing, a duplicate id; `assign_split` is deterministic and returns both values over a list of sources; `split_problems` flags `"How do I enable CORS?"` on test and a source shared across splits; `write_items` interrupted (monkeypatch `os.replace` to raise) leaves the previous file intact.
- [ ] **Step 2: Run** `.venv/Scripts/python -m pytest tests/test_golden_schema.py -q`. Expected: errors on import (`evals.golden.schema` missing).
- [ ] **Step 3: Implement** `evals/golden/schema.py` with the interfaces above. Tests are not a package dependency, so `evals` must not import the smoke test module: copy its five questions into a constant `DEV_ONLY_QUESTIONS` in `schema.py`, and add a test asserting the constant equals the smoke test's `CASES` questions.
- [ ] **Step 4: Run** the same command. Expected: all pass. Then the full suite: `.venv/Scripts/python -m pytest -q`. Expected: all pass.
- [ ] **Step 5: Commit** `feat: golden item schema, validation and split`.

### Task 2: Review tool

**Files:**
- Create: `evals/review.py`
- Test: `tests/test_review.py`

**Interfaces:**
- Consumes: Task 1 `GoldenItem`, `read_items`, `write_items`, `validate`; `rag.build_chunks.read_chunks`.
- Produces: `review(path: Path, chunks: list[Chunk], *, ask: Callable[[str], str], show: Callable[[str], None], pool: Callable[[str], list[Chunk]] = lambda q: []) -> int` (returns the number of items still unreviewed); `main(argv) -> int` for `python -m evals.review evals/golden/v0/items.jsonl`.

Behaviour, one item at a time, oldest unreviewed first (`status == "draft"`):
- Shows id, category, phrasing, the question, and for each gold the heading path plus the first 600 characters of that section's text (chunks of the section joined in order).
- Below that, the pool: the sections behind the union of the BM25 and dense top 5 for the question that are not already gold, numbered, each with its heading path and first 200 characters. Pooling lets the owner add other sections that also answer the question instead of approving one section blind. The pool comes from the injected `pool` callable; `main` builds it from BM25 plus dense when the model is available, BM25 only otherwise, and says which.
- Keys: `a` accept (status `accepted`, origin `human_reviewed`); `+` followed by pool numbers (`+2 4`) adds those sections to the gold and accepts (origin `human_corrected`; single-hop only, multi-hop uses edit); `e` edit (prompts for a new question, blank keeps it; then a new gold list as `source#anchor` separated by `;`, blank keeps it; status `accepted`, origin `human_corrected`; an edit that fails `validate` is refused with the problem and the item stays a draft); `r` reject (prompts for a reason into `review_note`, status `rejected`); `s` skip; `q` quit.
- Writes the whole file with `write_items` after every decision.
- On start, prints `N to review, M accepted, K rejected`.

- [ ] **Step 1: Write failing tests** with scripted `ask` answers: accept sets status and origin; `+2` adds the second pooled section to a single-hop item's gold and marks it `human_corrected`; pooled sections already in the gold are not listed; edit with a bad anchor is refused and the item stays draft; edit with a good anchor becomes `human_corrected`; reject stores the reason; quitting after two decisions leaves both on disk and a rerun starts at the third item (Review Focus 3); an exception raised by `ask` mid-run (simulated crash) leaves earlier decisions on disk.
- [ ] **Step 2: Run** `.venv/Scripts/python -m pytest tests/test_review.py -q`. Expected: import errors.
- [ ] **Step 3: Implement** `evals/review.py`.
- [ ] **Step 4: Run** the test file, then the full suite. Expected: all pass.
- [ ] **Step 5: Commit** `feat: golden review tool`.

### Task 3: Retrieval metrics and bootstrap

**Files:**
- Create: `evals/metrics/__init__.py`, `evals/metrics/retrieval.py`, `evals/metrics/stats.py`
- Test: `tests/test_retrieval_metrics.py`, `tests/test_stats.py`

**Interfaces:**
- Produces (`evals/metrics/retrieval.py`):
  - `matches(hits: list[Chunk], gold: list[GoldTarget], *, mode: str) -> list[int | None]`: for each rank, the index of the gold target the chunk hits, or None. `mode="all"` (multi-hop): each gold is credited once, at its first hit. `mode="any"` (single-hop, alternatives): only the first hit of any gold is credited; every later rank is None, so finding two alternatives earns no more than finding one.
  - `GoldTarget`: `source: str`, `anchor: str`, `start: int = -1`, `end: int = -1` (section span in the Document; -1 when unknown).
  - Hit rule: if both the chunk and the target have spans, the chunk hits when the overlap of `[chunk.start, chunk.end)` and `[target.start, target.end)` is at least half the chunk's length or at least half the section's length; otherwise it hits when `(source, anchor)` are equal. This anchor fallback is valid only for heading chunks, which never cross sections (P1b stat: 0 cross-section chunks); Task 5 asserts that.
  - Per-question metrics, each `float`, where `n_needed` is 1 for single-hop and the number of golds for multi-hop: `recall_at_k(m, k)` (1.0 if any credited match in the top k), `all_gold_at_k(m, n_needed, k)` (1.0 if `n_needed` credited matches in the top k; reported for multi-hop), `mrr_at_k(m, k)` (1 / rank of the first credited match within k, else 0), `ndcg_at_k(m, n_needed, k)` (binary gain on credited matches, ideal DCG from `min(n_needed, k)` matches).
- Produces (`evals/metrics/stats.py`):
  - `bootstrap_ci(values: Sequence[float], *, resamples=2000, alpha=0.05, seed=0) -> tuple[float, float, float]` (mean, low, high; percentile method).
  - `paired_delta(a: Sequence[float], b: Sequence[float], *, resamples=2000, alpha=0.05, seed=0) -> tuple[float, float, float]` (mean of `b - a`, low, high; same question indices resampled for both; raises ValueError on length mismatch).

- [ ] **Step 1: Write failing tests**: hand-computed examples. Two chunks of the same gold section at ranks 1 and 2 give `matches == [0, None]` in both modes, nDCG uses one gain (Review Focus 2). A single-hop item with two alternative golds found at ranks 1 and 3 gives `[0, None, None]` and nDCG@10 1.0. A multi-hop item with gold found at ranks 2 and 5: `recall_at_k(m, 4) == 1.0`, `all_gold_at_k(m, 2, 4) == 0.0`, `all_gold_at_k(m, 2, 10) == 1.0`, `mrr_at_k(m, 10) == 0.5`, nDCG@10 equals `(1/log2(3) + 1/log2(6)) / (1 + 1/log2(3))` to 1e-9. Span rule: a 100-character chunk overlapping a 1,000-character section by 60 characters hits; by 40 characters does not; a chunk covering 600 of a 1,000-character section hits. Anchor fallback when either span is -1. `bootstrap_ci([1.0]*10)` is `(1.0, 1.0, 1.0)`; same seed gives identical output twice; `paired_delta` of identical lists is `(0.0, 0.0, 0.0)`; length mismatch raises.
- [ ] **Step 2: Run** `.venv/Scripts/python -m pytest tests/test_retrieval_metrics.py tests/test_stats.py -q`. Expected: import errors.
- [ ] **Step 3: Implement** both modules (numpy `default_rng(seed)`, vectorized resampling).
- [ ] **Step 4: Run** the test files, then the full suite. Expected: all pass.
- [ ] **Step 5: Commit** `feat: retrieval metrics with bootstrap intervals`.

### Task 4: Draft golden v0

**Files:**
- Create: `evals/golden/worksheet.py`, `evals/golden/v0/items.jsonl`
- Test: `tests/test_golden_v0.py`

**Interfaces:**
- Consumes: Task 1 schema; `data/chunks.jsonl`.
- Produces: `python -m evals.golden.worksheet --seed 0 --n 90 > <scratchpad>/worksheet.md`: a deterministic sample of sections for drafting, stratified by page (at most 2 sections per page), skipping sources whose file name starts with `_`, sections whose text is under 200 characters, and `docs/en/docs/contributing.md`, `docs/en/docs/management*.md`, `docs/en/docs/help-fastapi.md`, `docs/en/docs/external-links.md`. Prints source, anchor, heading path and the section text.
- Produces: `evals/golden/v0/items.jsonl` with 100 drafted items, all `status: draft`, `label_origin: llm_drafted`, `drafted_by: claude-sonnet-5-5`, `docs_version` the pinned SHA:
  - 70 single-hop, 20 multi-hop (2 or 3 gold sections from different pages that must be combined), 10 unanswerable (plausible FastAPI-sounding questions the pinned docs do not answer, for example a setting that does not exist).
  - Half of the answerable items `phrasing: doc` (the docs' own words), half `paraphrase` (no distinctive term from the gold section).
  - Split by `assign_split` of the first gold's source. Multi-hop items pair only pages whose `assign_split` agrees, so no page straddles splits; single-hop alternatives likewise stay on pages of the same split. Unanswerable items alternate dev/test by id. Ids `v0-001`...`v0-100`.
  - The worksheet prints each page's `assign_split` so the drafter can pair pages correctly.

- [ ] **Step 1: Write failing tests** in `tests/test_golden_v0.py`: the committed file has 100 items, passes `validate` against `corpus_sections(read_chunks(data/chunks.jsonl))`, passes `split_problems`, has the category and phrasing counts above, and each split holds between 35 and 65 items. Count checks cover every item whatever its status (review changes status, question and gold, never category or phrasing), so they keep passing after Task 8's review. Plus a worksheet test: same seed gives identical output; no excluded source appears.
- [ ] **Step 2: Run** `.venv/Scripts/python -m pytest tests/test_golden_v0.py -q`. Expected: fails (file missing).
- [ ] **Step 3: Implement** `worksheet.py`; run it; draft the 100 items from the worksheet sections in batches of 20, appending each batch to `items.jsonl` and committing it before the next, so a context compaction cannot lose drafts (read each section; write the question a FastAPI user would ask; add alternative golds to a single-hop item only when another section clearly answers it too; multi-hop items pair sections whose combination the answer needs). If the split balance test fails, adjust which sampled sections are used, not the split function.
- [ ] **Step 4: Run** the test file, then the full suite. Expected: all pass.
- [ ] **Step 5: Commit** `feat: golden v0 drafts (100 items, unreviewed)`.

### Task 5: Retrieval runner

**Files:**
- Create: `evals/run_retrieval.py`
- Test: `tests/test_run_retrieval.py`

**Interfaces:**
- Consumes: Tasks 1 and 3; `rag.bm25.BM25Index`, `rag.dense.DenseIndex`, `rag.embed.Embedder`, `rag.hybrid.HybridRetriever`, `rag.config.Settings`.
- Produces:
  - `evaluate(retriever, items: list[GoldenItem], targets: Callable[[GoldRef], GoldTarget], *, k_values=(1, 4, 10)) -> dict`: only `status == "accepted"` items unless `include_drafts=True`; per question: id, split, category, phrasing, ranked chunk ids, and each metric at each k; aggregate: `bootstrap_ci` of each metric per split and per category; unanswerable items listed with their top score but excluded from metrics (Review Focus 4).
  - `served_systems(settings) -> dict[str, retriever]` (the embedder is built with `cache_dir=settings.model_cache_dir`): `bm25`, `dense` (a thin wrapper that embeds the query and calls `DenseIndex.search`), `hybrid` (a `HybridRetriever` started and waited on until `status()["retrieval"] == "hybrid"`, failing after 120 s), all over `data/chunks.jsonl` and `data/dense`.
  - `main(argv)`: `python -m evals.run_retrieval --systems bm25,dense,hybrid --split dev|test|all [--include-drafts] --out evals/results/retrieval-<split>.json`; prints a table (system, recall@4, MRR@10, nDCG@10, all-gold@10 for multi-hop, each with its interval).
  - For the committed heading chunks targets are `GoldTarget(source, anchor)` with no span, so the anchor fallback applies; it is valid because heading chunks never cross sections.
  - Output JSON keys: `systems`, `per_question`, `aggregate`, `golden_digest` (sha256 of the items file), `chunks_digest`, `settings` (top_k, min_dense_score, model name).

- [ ] **Step 1: Write failing tests** with a fake retriever over three fake chunks and four items (single-hop hit, single-hop miss, multi-hop half found, unanswerable): exact per-question values, unanswerable excluded, drafts excluded by default, JSON shape. One model-marked test runs `served_systems` hybrid on the 5 smoke questions written as items and expects recall@4 = 1.0.
- [ ] **Step 2: Run** `.venv/Scripts/python -m pytest tests/test_run_retrieval.py -q`. Expected: import errors.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** the test file, the full suite, and `RUN_MODEL_TESTS=1 .venv/Scripts/python -m pytest -q -m model`. Expected: all pass. Then a smoke run on the drafts: `.venv/Scripts/python -m evals.run_retrieval --systems bm25,hybrid --split dev --include-drafts --out <scratchpad>/drafts.json` prints a table (numbers are not published: drafts are unreviewed).
- [ ] **Step 5: Commit** `feat: retrieval runner over the golden set`.

### Task 6: Retrieval gate and CI workflow

**Files:**
- Create: `evals/ci_gate.py`, `.github/workflows/retrieval-check.yml`
- Test: `tests/test_ci_gate.py`

**Interfaces:**
- Consumes: Task 3 `paired_delta`; Task 5 output JSON.
- Produces:
  - `THRESHOLDS = {"recall@4": 0.05, "mrr@10": 0.05, "ndcg@10": 0.05}` (absolute drops).
  - `gate(baseline: dict, latest: dict, system: str = "hybrid") -> tuple[bool, list[str]]`: pairs per-question values by item id (ids present in both; a changed `golden_digest` or `chunks_digest` is reported as a line, not a failure, and pairing still uses common ids); fails a metric only when `mean drop > threshold` AND the upper bound of `paired_delta(baseline, latest)` is below 0. Returns pass and a markdown table (metric, baseline, latest, delta, 95% interval, verdict).
  - `main(argv)`: `python -m evals.ci_gate evals/results/baseline.json evals/results/latest.json`; prints the table; exit 1 on failure.
  - Workflow `retrieval-check.yml`, on `pull_request` and `push` to `master`, no secrets: checkout; Python 3.12; `pip install -c constraints.txt ".[dev]"`; set `MODEL_CACHE_DIR: ${{ github.workspace }}/models` in the job env and cache that directory with `actions/cache` keyed on `constraints.txt` and `rag/embed.py` (without the env var fastembed writes elsewhere and every run downloads the model again); `pytest -q`; `python -m evals.run_retrieval --systems bm25,hybrid --split all --out evals/results/latest.json`; `python -m evals.ci_gate evals/results/baseline.json evals/results/latest.json`; append the gate table to `$GITHUB_STEP_SUMMARY`; upload `evals/results/latest.json` as an artifact. Least-privilege `permissions: contents: read`. Pin actions to a major version.

- [ ] **Step 1: Write failing tests**: identical results pass; a uniform drop of 0.10 on 40 questions fails; a drop of 0.10 on one question out of 40 passes (CI includes 0); a drop of 0.04 everywhere passes (under threshold); mismatched digests are reported but do not fail; missing system raises with a clear message.
- [ ] **Step 2: Run** `.venv/Scripts/python -m pytest tests/test_ci_gate.py -q`. Expected: import errors.
- [ ] **Step 3: Implement** the gate and the workflow. Validate the workflow YAML parses (`python -c "import yaml, sys; yaml.safe_load(open(sys.argv[1]))" .github/workflows/retrieval-check.yml`; use the venv's PyYAML if present, otherwise skip this check and ledger it).
- [ ] **Step 4: Run** the test file, then the full suite. Expected: all pass.
- [ ] **Step 5: Commit** `feat: retrieval gate and PR workflow`.

### Task 7: Chunking ablation

**Files:**
- Create: `evals/ablate.py`, `evals/embed_cache.py`
- Modify: `rag/embed.py` (an optional `threads: int | None = 1` argument passed to `TextEmbedding`; default unchanged so serving keeps one thread)
- Test: `tests/test_ablate.py`, `tests/test_embed_cache.py`, addition to `tests/test_embed.py`

**Interfaces:**
- Consumes: Tasks 3 and 5; `rag.build_chunks` loading (needs `data/raw/fastapi`; skip with a clear message when absent); `rag.chunkers.chunk`; `rag.chunk_stats`.
- Produces:
  - `EmbeddingCache(path: Path, model: str)`: sqlite file, key `sha256(model + "\0" + text)`, value float32 bytes; `embed(texts, embed_fn) -> np.ndarray` embeds only the misses, in batches of 64. Default path `.cache/embeddings.sqlite` (add `.cache/` to `.gitignore`).
  - `CONFIGS`: `heading` (as served), `fixed` at sizes 256 and 512 with overlap 32, `recursive` at 256 and 512 with overlap 32. Each config builds chunks with spans for every corpus document, a BM25 index over them, dense vectors through the cache (bge-small, all threads), and the three systems `bm25`, `dense`, `hybrid` (fused with `rag.fusion.rrf`, no background thread).
  - Gold targets carry section spans from the loaded Documents (`Section.start`, `Section.end` of the section whose anchor matches), so span-based chunks are scored by overlap (P1b rule).
  - `main(argv)`: `python -m evals.ablate --split dev [--include-drafts] --out evals/results/ablation-dev.json` and a markdown table: config, system, chunks, recall@4, MRR@10, nDCG@10 (each with interval), and for each non-served row the paired delta against `heading/hybrid`.
- [ ] **Step 1: Write failing tests**: the cache embeds each text once across two calls (counting fake embed function); a key includes the model name; `Embedder(threads=None)` passes `threads=None` to a fake model factory; ablation on a two-document fake corpus with a fake embedder produces rows for every config and system, and a span-based chunk straddling two sections is credited only to the section it mostly covers.
- [ ] **Step 2: Run** `.venv/Scripts/python -m pytest tests/test_ablate.py tests/test_embed_cache.py tests/test_embed.py -q`. Expected: failures for the missing modules and argument.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** the test files and the full suite. Expected: all pass. Then a timing run on drafts: `.venv/Scripts/python -m evals.ablate --split dev --include-drafts --out <scratchpad>/ablation-drafts.json`; record its wall time and the cache size in the ledger.
- [ ] **Step 5: Commit** `feat: chunking ablation with an embedding cache`.

### Task 8: Owner review, baseline, docs, push

The owner delegated the review (see Global Constraints).

- [ ] **Step 1 (as delegated): Model review.** Dispatch a fresh reviewer agent (model opus) that has not seen the drafting. For each item it reads the gold sections and the pooled BM25 plus dense top 5 (written by a helper into a scratch worksheet), and returns accept, add-alternatives (pool sections), fix (new question or gold) or reject with a reason. Apply its decisions with `write_items`: accepted items `llm_reviewed`, changed items `llm_corrected`, `reviewed_by: claude-opus (fresh context)`. Ledger the accept, correct and reject counts. The original owner route follows, kept for a later human pass:

- [ ] **Step 1 (owner route, not run in v0): Hand the review to the owner.** The tool reads keyboard input, so the main route is the owner's own terminal: `cd` to the repo and run `.venv\Scripts\python -m evals.review evals/golden/v0/items.jsonl`. Check beforehand whether `!`-prefixed commands in this harness accept interactive input; offer that route only if they do. Tell them the item count and the expected time (about 30 seconds per item, about 50 minutes for 100, resumable). Wait for them to finish. Do not review on their behalf.
- [ ] **Step 2: Check the reviewed file.** Add `test_golden_v0_is_fully_reviewed` (no item has status `draft`; at least 60 accepted answerable items; every accepted item's origin is a reviewed or corrected value, never `llm_drafted`), watch it fail on the draft file first if it was written before the review, then run `.venv/Scripts/python -m pytest tests/test_golden_v0.py -q`. Report accepted, corrected and rejected counts; the correction rate is a published number (D12). Commit `data: golden v0 reviewed by the owner`.
- [ ] **Step 3: Baseline.** `.venv/Scripts/python -m evals.run_retrieval --systems bm25,dense,hybrid --split all --out evals/results/baseline.json`; then `python -m evals.ci_gate evals/results/baseline.json evals/results/baseline.json` exits 0.
- [ ] **Step 4: Ablation on dev.** `.venv/Scripts/python -m evals.ablate --split dev --out evals/results/ablation-dev.json`.
- [ ] **Step 5: Docs.** README: a "Results" section with the test-split numbers for the served system (labelled "golden v0, N reviewed questions") and the dev ablation table, both with intervals, and how labels were made (drafted by Claude in session, every item reviewed by a fresh Claude opus agent, no human review yet; correction rate). `docs/EVAL_STRATEGY.md`: the hit rule, the anchor fallback and why it is valid, the thresholds. `docs/TASKS.md`: tick review tool, golden v0, metrics, ablation (retrieval rows), PR check; move rerank rows and the hash-keyed artifact to P1e and the closed-book row to P2. `docs/DECISIONS.md`: findings (what the ablation showed, with intervals; anything the golden set could not separate).
- [ ] **Step 6: Final review** (opus reviewer, whole branch), fixes red first, then push to `master`. Confirm the workflow runs green on the push in GitHub Actions (`gh run list --workflow retrieval-check.yml`), and record its duration.
- [ ] **Step 7: Platform parity.** The baseline was computed on Windows; CI runs on Linux, where ONNX scores differ slightly and near-ties can swap ranks. Download the run's `latest.json` (upload it as a workflow artifact in Task 6) and diff its per-question ranked ids and metrics against `baseline.json`. If any differ, commit CI's file as the baseline (`data: baseline from CI (Linux)`), ledger the number of questions that differed, and confirm the next run passes.
