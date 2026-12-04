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
from evals.candidates import DENSE, RERANKERS, SPARSE, CandidateFailed, DenseCandidate, RerankCandidate, SparseCandidate, check_parity, describe, embed_cached
from evals.embed_cache import DEFAULT_PATH as DEFAULT_CACHE
from evals.embedders import EmbedderUnavailable
from evals.golden.schema import DEV_ONLY_QUESTIONS, GoldenItem, corpus_sections, read_items, split_problems, validate
from evals.metrics.retrieval import GoldTarget
from evals.run_retrieval import DEFAULT_ITEMS, _sha256, evaluate
from evals.metrics.stats import paired_delta
from evals.select import select
from rag.bm25 import BM25Index, index_text
from rag.fusion import rrf
from rag.types import Chunk, Hit

K_VALUES = (1, 4, 10)
DEPTH = max(K_VALUES)
PRIMARY = "recall@4"
STAGES = ("dense", "sparse", "fusion", "rerank")
CANDIDATES, RRF_K = 20, 60
FUSION_COST = {"dense-only": (0,), "fused": (1,)}
RERANK_COST = {"none": (0,), "colbert": (1,), "cross-encoder": (2,)}
RERANK_BY_NAME = {r.name: r for r in RERANKERS}
WARMUP, PASSES = 5, 3
RERANK_LATENCY_QUESTIONS = 20  # a large cross-encoder takes seconds per query on one thread
CORPUS_THREADS = 4  # all cores plus big batches ran the laptop out of memory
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


def _latency(fn: Callable[[str], Any], questions: list[str], runtime: str, passes: int | None = None, warmup: int = WARMUP) -> dict[str, Any]:
    if passes is None:
        passes = PASSES if runtime != "hosted" else 1
    for q in questions[:warmup]:
        fn(q)
    times = []
    for _ in range(passes):
        for q in questions:
            began = time.perf_counter()
            fn(q)
            times.append((time.perf_counter() - began) * 1000)
    return {"p50": float(np.percentile(times, 50)), "p95": float(np.percentile(times, 95)), "n": len(times), "runtime": runtime}


def _unload(embedder: Any) -> None:
    """Ollama models leave the GPU between candidates, so the next one is not pushed onto the CPU."""
    try:
        if embedder is not None and hasattr(embedder, "unload"):
            embedder.unload()
    except Exception:
        pass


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
        emb = None
        try:
            emb = factory(c, CORPUS_THREADS)
            meta = describe(c, emb)
            docs = embed_cached(c, emb, texts, "doc", cache)
            check_parity(c, emb, texts[0], docs[0])
            qv = embed_cached(c, emb, questions, "query", cache)
            check_parity(c, emb, questions[0], qv[0], role="query")
        except Exception as e:  # a model that fails in its runtime is dropped, not moved (spec)
            rows[c.name] = _not_run(e)
            continue
        finally:
            _unload(emb)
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
            timed = factory(c, 1) if c.runtime == "fastembed" else factory(c, CORPUS_THREADS)
            row["latency_ms"] = _latency(lambda q, e=timed, n=name: store.dense(n, e.embed_query(q), DEPTH), questions, _runtime_label(c))
            _unload(timed)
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
            emb = factory(c, CORPUS_THREADS)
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


class _Pipeline:
    """Cached vectors and loaded models for one dense model D and one sparse model S, plus
    optional rerankers, over one in-memory store. Scored runs use cached query vectors;
    `live` re-embeds each question with one-thread models for latency."""

    def __init__(self, D: DenseCandidate, S: SparseCandidate, chunks: list[Chunk], questions: list[str], cache: Path, factory: Factory, *, served: bool = False, rerankers: tuple = ()) -> None:
        texts = [index_text(c) for c in chunks]
        self.D, self.S, self._factory = D, S, factory
        self.texts = {c.id: t for c, t in zip(chunks, texts)}
        self.bm25 = BM25Index.build(chunks)
        dense_cands = [D] + ([DENSE_BY_NAME["bge-small"]] if served and D.name != "bge-small" else [])
        dense: dict[str, np.ndarray] = {}
        self.qd: dict[str, dict[str, np.ndarray]] = {}
        for cand in dense_cands:
            emb = factory(cand, CORPUS_THREADS)
            docs = embed_cached(cand, emb, texts, "doc", cache)
            check_parity(cand, emb, texts[0], docs[0])
            dense[cand.name] = docs
            self.qd[cand.name] = dict(zip(questions, embed_cached(cand, emb, questions, "query", cache)))
        sparse: dict[str, tuple[list, bool]] = {}
        self.qs: dict[str, Any] = {}
        if S.model_id != "bm25s":
            se = factory(S, CORPUS_THREADS)
            sparse[S.name] = (se.embed_documents(texts), S.idf)
            self.qs = {q: se.embed_query(q) for q in questions}
        colbert: dict[str, list] = {}
        self.qc: dict[str, np.ndarray] = {}
        self.models: dict[str, Any] = {}
        for rr in rerankers:
            m = factory(rr, CORPUS_THREADS)
            self.models[rr.name] = m
            if rr.kind == "colbert":
                colbert[rr.name] = m.embed_documents(texts)
                self.qc = {q: m.embed_query(q) for q in questions}
        self.store = BakeoffStore.build(chunks, dense=dense, sparse=sparse, colbert=colbert)
        self._live: dict[str, Any] = {}

    def _sparse_hits(self, q: str, k: int, qsparse: Any = None) -> list[Hit]:
        if self.S.model_id == "bm25s":
            return self.bm25.search(q, k)
        return self.store.sparse(self.S.name, self.qs[q] if qsparse is None else qsparse, k)

    def base(self, fusion: str, q: str, k: int, *, qvec: Any = None, qsparse: Any = None) -> list[Hit]:
        vec = self.qd[self.D.name][q] if qvec is None else qvec
        if fusion == "dense-only":
            return self.store.dense(self.D.name, vec, k)
        depth = max(k, CANDIDATES)
        return rrf([self._sparse_hits(q, depth, qsparse), self.store.dense(self.D.name, vec, depth)], k, RRF_K)

    def served(self, q: str, k: int) -> list[Hit]:
        depth = max(k, CANDIDATES)
        return rrf([self.bm25.search(q, depth), self.store.dense("bge-small", self.qd["bge-small"][q], depth)], k, RRF_K)

    def rerank(self, name: str, q: str, cands: list[Hit], k: int, *, model: Any = None, qmulti: Any = None) -> list[Hit]:
        if name == "none":
            return cands[:k]
        if RERANK_BY_NAME[name].kind == "colbert":
            return self.store.rerank(name, self.qc[q] if qmulti is None else qmulti, cands, k)
        scores = (model or self.models[name]).score(q, [self.texts[h.chunk.id] for h in cands])
        order = sorted(range(len(cands)), key=lambda i: -scores[i])[:k]
        return [Hit(chunk=cands[i].chunk, score=float(scores[i]), rank=n) for n, i in enumerate(order, start=1)]

    def pipeline(self, fusion: str, rerank: str, q: str, k: int) -> list[Hit]:
        return self.rerank(rerank, q, self.base(fusion, q, max(k, CANDIDATES)), k)

    def _one_thread(self, cand: Any) -> Any:
        if cand.name not in self._live:
            local = getattr(cand, "runtime", "fastembed") == "fastembed"
            self._live[cand.name] = self._factory(cand, 1 if local else CORPUS_THREADS)
        return self._live[cand.name]

    def live(self, fusion: str, rerank: str, q: str) -> list[Hit]:
        """End to end with every question embedded now, one CPU thread for local models."""
        vec = self._one_thread(self.D).embed_query(q)
        qsparse = self._one_thread(self.S).embed_query(q) if fusion == "fused" and self.S.model_id != "bm25s" else None
        cands = self.base(fusion, q, CANDIDATES, qvec=vec, qsparse=qsparse)
        return self.rerank_live(rerank, q, cands)

    def rerank_live(self, rerank: str, q: str, cands: list[Hit]) -> list[Hit]:
        if rerank == "none":
            return cands[:DEPTH]
        cand = RERANK_BY_NAME[rerank]
        m = self._one_thread(cand)
        if cand.kind == "colbert":
            return self.rerank(rerank, q, cands, DEPTH, qmulti=m.embed_query(q))
        return self.rerank(rerank, q, cands, DEPTH, model=m)


def _accepted_questions(items: list[GoldenItem]) -> list[str]:
    return list(dict.fromkeys(i.question for i in items if i.status == "accepted"))


def _stage_error(e: Exception) -> dict[str, Any]:
    return {"error": _not_run(e)["reason"], "rows": {}, "selection": None}


def run_fusion(D: DenseCandidate, S: SparseCandidate, chunks: list[Chunk], items: list[GoldenItem], cache: Path, factory: Factory) -> dict[str, Any]:
    served = (D.name, S.name) != ("bge-small", "bm25s")
    questions = _accepted_questions(items)
    try:
        pipe = _Pipeline(D, S, chunks, questions, cache, factory, served=served)
    except Exception as e:
        return _stage_error(e)
    rows: dict[str, dict] = {}
    for name in FUSION_COST:
        rows[name] = {"status": "ok", "evaluation": evaluate(_Retriever(lambda q, k, f=name: pipe.base(f, q, k)), items, _target, k_values=K_VALUES)}
        try:
            rows[name]["latency_ms"] = _latency(lambda q, f=name: pipe.live(f, "none", q), questions, _runtime_label(D))
        except Exception as e:
            rows[name]["latency_ms"] = {"error": _not_run(e)["reason"], "runtime": _runtime_label(D)}
    if served:
        rows["served"] = {"status": "ok", "evaluation": evaluate(_Retriever(pipe.served), items, _target, k_values=K_VALUES)}
    result: dict[str, Any] = {"pipeline": {"dense": D.name, "sparse": S.name}, "rows": rows}
    result["selection"] = _selection({n: rows[n] for n in FUSION_COST}, items, lambda n: FUSION_COST[n])
    if S.model_id != "bm25s":  # same inputs through Qdrant's own fusion must rank the same
        asked = [i for i in items if i.status == "accepted"]
        differ = sum(
            [h.chunk.id for h in pipe.store.fused(D.name, pipe.qd[D.name][i.question], S.name, pipe.qs[i.question], DEPTH, candidates=CANDIDATES, rrf_k=RRF_K)]
            != [h.chunk.id for h in pipe.base("fused", i.question, DEPTH)]
            for i in asked
        )
        result["engine_check"] = {"questions": len(asked), "differ": differ}
    return result


def run_rerank(D: DenseCandidate, S: SparseCandidate, fusion: str, chunks: list[Chunk], items: list[GoldenItem], cache: Path, factory: Factory) -> dict[str, Any]:
    questions = _accepted_questions(items)
    try:
        pipe = _Pipeline(D, S, chunks, questions, cache, factory, rerankers=RERANKERS)
    except Exception as e:
        return _stage_error(e)
    rows: dict[str, dict] = {}
    for name in RERANK_COST:
        rows[name] = {"status": "ok", "evaluation": evaluate(_Retriever(lambda q, k, r=name: pipe.pipeline(fusion, r, q, k)), items, _target, k_values=K_VALUES)}
        try:
            sample = questions[:RERANK_LATENCY_QUESTIONS]
            rows[name]["latency_ms"] = _latency(lambda q, r=name: pipe.live(fusion, r, q), sample, "cpu-1-thread", passes=1, warmup=2)
            if name != "none":
                rows[name]["rerank_ms"] = _latency(lambda q, r=name: pipe.rerank_live(r, q, pipe.base(fusion, q, CANDIDATES)), sample, "cpu-1-thread", passes=1, warmup=0)
        except Exception as e:
            rows[name]["latency_ms"] = {"error": _not_run(e)["reason"], "runtime": "cpu-1-thread"}
    return {"pipeline": {"dense": D.name, "sparse": S.name, "fusion": fusion, "candidates": CANDIDATES}, "rows": rows, "selection": _selection(rows, items, lambda n: RERANK_COST[n])}


def run_confirm(dev: dict[str, Any], chunks: list[Chunk], items: list[GoldenItem], cache: Path, factory: Factory) -> dict[str, Any]:
    """The test split, once: the pipeline the dev run chose against the served one."""
    win = {stage: dev["stages"][stage]["selection"]["winner"] for stage in STAGES}
    D, S = DENSE_BY_NAME[win["dense"]], SPARSE_BY_NAME[win["sparse"]]
    rerankers = (RERANK_BY_NAME[win["rerank"]],) if win["rerank"] != "none" else ()
    pipe = _Pipeline(D, S, chunks, _accepted_questions(items), cache, factory, served=True, rerankers=rerankers)
    rows = {
        "chosen": {"status": "ok", "evaluation": evaluate(_Retriever(lambda q, k: pipe.pipeline(win["fusion"], win["rerank"], q, k)), items, _target, k_values=K_VALUES)},
        "served": {"status": "ok", "evaluation": evaluate(_Retriever(pipe.served), items, _target, k_values=K_VALUES)},
    }
    ids = _answerable(items)
    per = {n: {q["id"]: q for q in r["evaluation"]["per_question"]} for n, r in rows.items()}
    vs = {m: [float(x) for x in paired_delta([per["served"][i][m] for i in ids], [per["chosen"][i][m] for i in ids])] for m in (PRIMARY, "mrr@10", "ndcg@10")}
    return {"pipeline": win, "rows": rows, "selection": None, "vs_served": vs}


def _fmt(ci: list[float]) -> str:
    return f"{ci[0]:.3f} [{ci[1]:.3f}, {ci[2]:.3f}]"


def _print_stage(stage: str, result: dict[str, Any], split: str) -> None:
    print(f"\n== {stage} ==")
    if "error" in result:
        print(f"stage not run: {result['error']}")
        return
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
    if "vs_served" in result:
        print("chosen minus served: " + ", ".join(f"{m} {_fmt(v)}" for m, v in result["vs_served"].items()))
    if "engine_check" in result:
        print(f"Qdrant fusion vs our RRF: {result['engine_check']['differ']} of {result['engine_check']['questions']} questions differ")
    if sel:
        print(f"winner: {sel.get('winner')}   cpu winner: {result.get('cpu_winner', '-')}")


def _names(value: str, known: dict[str, Any], parser: argparse.ArgumentParser, flag: str) -> list:
    names = [n for n in value.split(",") if n]
    unknown = [n for n in names if n not in known]
    if unknown:
        parser.error(f"{flag}: unknown candidates {unknown}; known: {sorted(known)}")
    return [known[n] for n in names]


def main(argv: list[str] | None = None, *, factory: Factory | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m evals.bakeoff", description="Staged embedding bake-off on the golden set.")
    parser.add_argument("--stages", default=",".join(STAGES))
    parser.add_argument("--confirm", type=Path, help="dev results JSON: score only its chosen pipeline and the served one (test split, once)")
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
    if args.confirm and args.split != "test":
        parser.error("--confirm scores the held-out test split; pass --split test")
    if args.split == "test" and not args.confirm:
        parser.error("the test split runs once, on the pipeline dev chose: pass --confirm <dev results>")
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
    if args.confirm:
        results["confirm"] = run_confirm(json.loads(args.confirm.read_text(encoding="utf-8")), chunks, items, args.cache, factory)
        _print_stage("confirm", results["confirm"], args.split)
        stages = []
    if "dense" in stages:
        results["dense"] = run_dense(dense, chunks, items, args.cache, factory)
        _print_stage("dense", results["dense"], args.split)
    if "sparse" in stages:
        results["sparse"] = run_sparse(sparse, chunks, items, factory)
        _print_stage("sparse", results["sparse"], args.split)

    def winner(stage: str, default: str) -> str:
        sel = results.get(stage, {}).get("selection")
        return sel["winner"] if sel else default

    D = DENSE_BY_NAME[winner("dense", dense[0].name)]
    S = SPARSE_BY_NAME[winner("sparse", sparse[0].name)]
    if "fusion" in stages:
        results["fusion"] = run_fusion(D, S, chunks, items, args.cache, factory)
        _print_stage("fusion", results["fusion"], args.split)
    if "rerank" in stages:
        results["rerank"] = run_rerank(D, S, winner("fusion", "fused"), chunks, items, args.cache, factory)
        _print_stage("rerank", results["rerank"], args.split)

    import fastembed
    from importlib.metadata import version

    payload = {
        "split": args.split,
        "golden_digest": _sha256(args.items),
        "chunks_digest": chunk_digest(chunks),
        "stages": results,
        "settings": {"primary": PRIMARY, "k_values": list(K_VALUES), "fastembed": fastembed.__version__, "qdrant_client": version("qdrant-client"), "nonsense_gate": "off", "candidates": CANDIDATES, "rrf_k": RRF_K},
    }
    out = args.out or Path(f"evals/results/bakeoff-{args.split}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
