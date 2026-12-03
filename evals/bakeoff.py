"""Staged embedding bake-off on the golden set (D17; P1e part 2).

Usage: python -m evals.bakeoff [--stages dense,sparse,fusion,rerank] [--split dev]
       [--dense NAMES] [--sparse NAMES] [--env-file .env] [--cache PATH] [--out PATH]

Each stage scores its candidates with `evaluate()` on the served heading chunks (gold by
anchor, as `evals.run_retrieval` scores them), picks a winner with the D17 rule
(`evals.select`) on per-question recall@4, and names the best model that serves on one CPU.
Corpus and query vectors come from the sqlite cache; bake-off vectors are never committed.
Retrievers here apply no nonsense gate; each dense row reports its top-cosine spread instead.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from evals.bakeoff_store import BakeoffStore
from evals.candidates import DENSE, SPARSE, CandidateFailed, DenseCandidate, SparseCandidate, check_parity, describe, embed_cached
from evals.embed_cache import DEFAULT_PATH as DEFAULT_CACHE
from evals.embedders import EmbedderUnavailable
from evals.golden.schema import DEV_ONLY_QUESTIONS, GoldenItem, corpus_sections, read_items, split_problems, validate
from evals.metrics.retrieval import GoldTarget
from evals.run_retrieval import DEFAULT_ITEMS, _sha256, evaluate
from evals.select import select
from rag.bm25 import BM25Index, index_text
from rag.types import Chunk, Hit

K_VALUES = (1, 4, 10)
DEPTH = max(K_VALUES)
PRIMARY = "recall@4"
STAGES = ("dense", "sparse")
WARMUP, PASSES = 5, 3
DENSE_BY_NAME = {c.name: c for c in DENSE}
SPARSE_BY_NAME = {c.name: c for c in SPARSE}

Factory = Callable[[Any, "int | None"], Any]


class _Retriever:
    """Adapts a `(question, k) -> hits` function to the `evaluate()` interface."""

    def __init__(self, fn: Callable[[str, int], list[Hit]]) -> None:
        self._fn = fn

    def search(self, query: str, k: int, project: str | None = None) -> list[Hit]:
        return self._fn(query, k)


def _read_corpus(settings) -> list[Chunk]:
    from rag.build_chunks import read_chunks

    return read_chunks(Path(settings.chunks_path))


def _target(ref) -> GoldTarget:
    return GoldTarget(ref.source, ref.anchor)


def _default_factory(settings) -> Factory:
    def make(candidate: Any, threads: int | None) -> Any:
        return candidate.embedder(threads=threads, cache_dir=settings.model_cache_dir)

    return make


def _not_run(e: Exception) -> dict[str, str]:
    reason = str(e) if isinstance(e, (EmbedderUnavailable, CandidateFailed)) else f"{type(e).__name__}: {e}"
    return {"status": "not run", "reason": reason}


def _spread(values: list[float]) -> list[float]:
    return [float(np.min(values)), float(np.median(values)), float(np.max(values))] if values else []


def _latency(fn: Callable[[str], Any], questions: list[str], runtime: str) -> dict[str, Any]:
    passes = PASSES if runtime != "hosted" else 1
    for q in questions[:WARMUP]:
        fn(q)
    times = []
    for _ in range(passes):
        for q in questions:
            began = time.perf_counter()
            fn(q)
            times.append((time.perf_counter() - began) * 1000)
    return {"p50": float(np.percentile(times, 50)), "p95": float(np.percentile(times, 95)), "n": len(times), "runtime": runtime}


def _runtime_label(candidate: Any) -> str:
    runtime = getattr(candidate, "runtime", "fastembed")
    return {"fastembed": "cpu-1-thread", "ollama": "ollama-gpu"}.get(runtime, "hosted")


def _answerable(items: list[GoldenItem]) -> list[str]:
    return [i.id for i in items if i.status == "accepted" and i.category != "unanswerable"]


def _selection(rows: dict[str, dict], items: list[GoldenItem], cost: Callable[[str], tuple]) -> dict | None:
    ok = {n: r for n, r in rows.items() if r["status"] == "ok"}
    if not ok:
        return None
    ids = _answerable(items)
    scores = {n: [{q["id"]: q for q in r["evaluation"]["per_question"]}[i][PRIMARY] for i in ids] for n, r in ok.items()}
    return select(scores, {n: cost(n) for n in ok})


def run_dense(cands: list[DenseCandidate], chunks: list[Chunk], items: list[GoldenItem], cache: Path, factory: Factory) -> dict[str, Any]:
    texts = [index_text(c) for c in chunks]
    questions = list(dict.fromkeys(i.question for i in items if i.status == "accepted"))
    rows: dict[str, dict] = {}
    vectors: dict[str, np.ndarray] = {}
    queries: dict[str, dict[str, np.ndarray]] = {}
    for c in cands:
        try:
            emb = factory(c, None)
            meta = describe(c, emb)
            docs = embed_cached(c, emb, texts, "doc", cache)
            check_parity(c, emb, texts[0], docs[0])
            qv = embed_cached(c, emb, questions, "query", cache)
        except Exception as e:  # a model that fails in its runtime is dropped, not moved (spec)
            rows[c.name] = _not_run(e)
            continue
        vectors[c.name], queries[c.name] = docs, dict(zip(questions, qv))
        rows[c.name] = {"status": "ok", "meta": meta}
    store = BakeoffStore.build(chunks, dense=vectors) if vectors else None
    for c in cands:
        if c.name not in vectors:
            continue
        name, qmap = c.name, queries[c.name]
        row = rows[name]
        row["evaluation"] = evaluate(_Retriever(lambda q, k, n=name, m=qmap: store.dense(n, m[q], k)), items, _target, k_values=K_VALUES)
        tops = {i.id: store.dense(name, qmap[i.question], 1) for i in items if i.status == "accepted"}
        row["top_cosine"] = {
            "answerable": _spread([tops[i][0].score for i in _answerable(items) if tops[i]]),
            "unanswerable": _spread([tops[i.id][0].score for i in items if i.status == "accepted" and i.category == "unanswerable" and tops[i.id]]),
        }
        try:
            timed = factory(c, 1) if c.runtime == "fastembed" else factory(c, None)
            row["latency_ms"] = _latency(lambda q, e=timed, n=name: store.dense(n, e.embed_query(q), DEPTH), questions, _runtime_label(c))
        except Exception as e:
            row["latency_ms"] = {"error": _not_run(e)["reason"], "runtime": _runtime_label(c)}
    by_name = {c.name: c for c in cands}
    selection = _selection(rows, items, lambda n: (by_name[n].tier, by_name[n].size_gb))
    cpu_rows = {n: r for n, r in rows.items() if by_name[n].tier == 0}
    cpu = _selection(cpu_rows, items, lambda n: (by_name[n].tier, by_name[n].size_gb))
    return {"rows": rows, "selection": selection, "cpu_winner": cpu["winner"] if cpu else None}


def run_sparse(cands: list[SparseCandidate], chunks: list[Chunk], items: list[GoldenItem], factory: Factory) -> dict[str, Any]:
    texts = [index_text(c) for c in chunks]
    questions = list(dict.fromkeys(i.question for i in items if i.status == "accepted"))
    rows: dict[str, dict] = {}
    vectors: dict[str, tuple[list, bool]] = {}
    queries: dict[str, dict[str, Any]] = {}
    bm25 = BM25Index.build(chunks)
    for c in cands:
        if c.model_id == "bm25s":
            rows[c.name] = {"status": "ok", "meta": {"runtime": "bm25s", "model_id": "bm25s"}}
            continue
        try:
            emb = factory(c, None)
            vectors[c.name] = (emb.embed_documents(texts), c.idf)
            queries[c.name] = {q: emb.embed_query(q) for q in questions}
            rows[c.name] = {"status": "ok", "meta": {"runtime": "fastembed", "model_id": c.model_id, "idf": str(c.idf)}}
        except Exception as e:
            rows[c.name] = _not_run(e)
    store = BakeoffStore.build(chunks, dense={}, sparse=vectors) if vectors else None
    for c in cands:
        row = rows[c.name]
        if row["status"] != "ok":
            continue
        if c.model_id == "bm25s":
            fn = lambda q, k: bm25.search(q, k)  # noqa: E731
            timed_fn = lambda q: bm25.search(q, DEPTH)  # noqa: E731
        else:
            fn = lambda q, k, n=c.name: store.sparse(n, queries[n][q], k)  # noqa: E731
            try:
                timed = factory(c, 1)
            except Exception as e:
                timed = None
                row["latency_ms"] = {"error": _not_run(e)["reason"], "runtime": "cpu-1-thread"}
            timed_fn = (lambda q, e=timed, n=c.name: store.sparse(n, e.embed_query(q), DEPTH)) if timed else None
        row["evaluation"] = evaluate(_Retriever(fn), items, _target, k_values=K_VALUES)
        if timed_fn:
            row["latency_ms"] = _latency(timed_fn, questions, "cpu-1-thread")
    by_name = {c.name: c for c in cands}
    selection = _selection(rows, items, lambda n: (by_name[n].size_gb,))
    return {"rows": rows, "selection": selection, "cpu_winner": selection["winner"] if selection else None}


def _fmt(ci: list[float]) -> str:
    return f"{ci[0]:.3f} [{ci[1]:.3f}, {ci[2]:.3f}]"


def _print_stage(stage: str, result: dict[str, Any], split: str) -> None:
    print(f"\n== {stage} ==")
    print(f"{'name':20} {'status':8} {'recall@4':22} {'mrr@10':22} {'ndcg@10':22} {'recall@4 vs winner':24} latency p50/p95 ms")
    sel = result["selection"] or {}
    for name, row in result["rows"].items():
        if row["status"] != "ok":
            print(f"{name:20} not run: {row['reason']}")
            continue
        agg = row["evaluation"]["aggregate"].get(split) or row["evaluation"]["aggregate"]["all"]
        a = agg["all"]
        delta = sel.get("vs_winner", {}).get(name)
        lat = row.get("latency_ms", {})
        lat_s = f"{lat['p50']:.1f}/{lat['p95']:.1f} ({lat['runtime']})" if "p50" in lat else lat.get("error", "-")
        print(f"{name:20} {'ok':8} {_fmt(a['recall@4']):22} {_fmt(a['mrr@10']):22} {_fmt(a['ndcg@10']):22} {(_fmt(delta) if delta else '-'):24} {lat_s}")
    print(f"winner: {sel.get('winner')}   cpu winner: {result.get('cpu_winner')}")


def _names(value: str, known: dict[str, Any], parser: argparse.ArgumentParser, flag: str) -> list:
    names = [n for n in value.split(",") if n]
    unknown = [n for n in names if n not in known]
    if unknown:
        parser.error(f"{flag}: unknown candidates {unknown}; known: {sorted(known)}")
    return [known[n] for n in names]


def main(argv: list[str] | None = None, *, factory: Factory | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m evals.bakeoff", description="Staged embedding bake-off on the golden set.")
    parser.add_argument("--stages", default="dense,sparse")
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    parser.add_argument("--dense", default=",".join(DENSE_BY_NAME))
    parser.add_argument("--sparse", default=",".join(SPARSE_BY_NAME))
    parser.add_argument("--items", type=Path, default=DEFAULT_ITEMS)
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--env-file", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    stages = [s for s in args.stages.split(",") if s]
    bad = [s for s in stages if s not in STAGES]
    if bad:
        parser.error(f"--stages: unknown {bad}; known: {list(STAGES)}")
    dense = _names(args.dense, DENSE_BY_NAME, parser, "--dense")
    sparse = _names(args.sparse, SPARSE_BY_NAME, parser, "--sparse")

    from rag.build_chunks import chunk_digest
    from rag.config import Settings
    from rag.qdrant_index import load_env_file

    load_env_file(args.env_file)
    settings = Settings.from_env()
    factory = factory or _default_factory(settings)
    chunks = _read_corpus(settings)
    all_items = read_items(args.items)
    problems = validate(all_items, corpus_sections(chunks)) + split_problems(all_items, DEV_ONLY_QUESTIONS)
    if problems:
        print("The golden set does not match the corpus; fix it before scoring:", *problems, sep="\n  ", file=sys.stderr)
        return 1
    items = [i for i in all_items if i.split == args.split]

    results: dict[str, Any] = {}
    if "dense" in stages:
        results["dense"] = run_dense(dense, chunks, items, args.cache, factory)
        _print_stage("dense", results["dense"], args.split)
    if "sparse" in stages:
        results["sparse"] = run_sparse(sparse, chunks, items, factory)
        _print_stage("sparse", results["sparse"], args.split)

    import fastembed
    from importlib.metadata import version

    payload = {
        "split": args.split,
        "golden_digest": _sha256(args.items),
        "chunks_digest": chunk_digest(chunks),
        "stages": results,
        "settings": {"primary": PRIMARY, "k_values": list(K_VALUES), "fastembed": fastembed.__version__, "qdrant_client": version("qdrant-client"), "nonsense_gate": "off"},
    }
    out = args.out or Path(f"evals/results/bakeoff-{args.split}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
