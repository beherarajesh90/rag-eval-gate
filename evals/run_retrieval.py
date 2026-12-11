"""Score retrievers against the golden set.

Usage: python -m evals.run_retrieval [--systems bm25,dense,hybrid] [--split dev|test|all]
       [--include-drafts] [--out evals/results/retrieval-<split>.json]

Any retriever with `search(query, k, project=None) -> list[Hit]` can be scored. Single-hop
items count any of their gold sections; multi-hop items need all of them. Unanswerable
items are listed with their top score but kept out of the metrics.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import numpy as np

from evals.golden.schema import DEV_ONLY_QUESTIONS, GoldenItem, GoldRef, corpus_sections, read_items, split_problems, validate
from evals.metrics.retrieval import GoldTarget, all_gold_at_k, matches, mrr_at_k, ndcg_at_k, recall_at_k
from evals.metrics.stats import bootstrap_ci

DEFAULT_ITEMS = Path("evals/golden/v0/items.jsonl")
METRICS = ("recall", "mrr", "ndcg", "all_gold")
SYSTEMS = ("bm25", "dense", "hybrid", "served", "qdrant-dense", "qdrant-ours", "qdrant-hybrid")


def _question_metrics(m: list[int | None], n_needed: int, k_values: Iterable[int]) -> dict[str, float]:
    out: dict[str, float] = {}
    for k in k_values:
        out[f"recall@{k}"] = recall_at_k(m, k)
        out[f"mrr@{k}"] = mrr_at_k(m, k)
        out[f"ndcg@{k}"] = ndcg_at_k(m, n_needed, k)
        out[f"all_gold@{k}"] = all_gold_at_k(m, n_needed, k)
    return out


def evaluate(
    retriever,
    items: list[GoldenItem],
    targets: Callable[[GoldRef], GoldTarget],
    *,
    k_values: tuple[int, ...] = (1, 4, 10),
    include_drafts: bool = False,
) -> dict[str, Any]:
    depth = max(k_values)
    per_question: list[dict[str, Any]] = []
    for it in items:
        if it.status == "rejected" or (it.status == "draft" and not include_drafts):
            continue
        hits = retriever.search(it.question, depth)
        row: dict[str, Any] = {
            "id": it.id,
            "split": it.split,
            "category": it.category,
            "phrasing": it.phrasing,
            "ranked": [h.chunk.id for h in hits],
        }
        if it.category == "unanswerable":
            row["top_score"] = hits[0].score if hits else None
        else:
            mode, n_needed = ("all", len(it.gold)) if it.category == "multi-hop" else ("any", 1)
            m = matches([h.chunk for h in hits], [targets(g) for g in it.gold], mode=mode)
            row.update(_question_metrics(m, n_needed, k_values))
        per_question.append(row)
    return {"per_question": per_question, "aggregate": _aggregate(per_question, k_values)}


def _aggregate(rows: list[dict[str, Any]], k_values: tuple[int, ...]) -> dict[str, Any]:
    scored = [r for r in rows if r["category"] != "unanswerable"]
    out: dict[str, Any] = {}
    for split in ("all", "dev", "test"):
        in_split = [r for r in scored if split == "all" or r["split"] == split]
        if not in_split:
            continue
        groups = {"all": in_split}
        for cat in ("single-hop", "multi-hop"):
            if any(r["category"] == cat for r in in_split):
                groups[cat] = [r for r in in_split if r["category"] == cat]
        out[split] = {
            name: {"n": len(rs), **{f"{m}@{k}": list(bootstrap_ci([r[f"{m}@{k}"] for r in rs])) for m in METRICS for k in k_values}}
            for name, rs in groups.items()
        }
    return out


class DenseRetriever:
    def __init__(self, dense, embedder) -> None:
        self._dense, self._embedder = dense, embedder

    def search(self, query: str, k: int, project: str | None = None):
        return self._dense.search(self._embedder.embed_query(query), k, project)


def served_systems(settings, names: Iterable[str]) -> dict[str, Any]:
    """The configuration the live service runs: committed heading chunks, BM25, the
    committed dense vectors and bge-small. Gold targets for these chunks carry no span,
    so the anchor rule applies, which is exact because heading chunks never cross sections.

    Qdrant systems (P1e) read the collection built by `python -m rag.qdrant_index` from the
    target the settings name: `qdrant-dense` (Qdrant search), `qdrant-ours` (BM25 plus
    Qdrant dense, fused by our RRF: must equal `hybrid`), `qdrant-hybrid` (Qdrant/bm25 plus
    dense, fused inside Qdrant)."""
    from rag.bm25 import BM25Index
    from rag.build_chunks import read_chunks
    from rag.dense import DenseIndex, DenseUnavailable
    from rag.embed import Embedder
    from rag.hybrid import HybridRetriever

    names = list(names)
    unknown = set(names) - set(SYSTEMS)
    if unknown:
        raise ValueError(f"unknown systems: {sorted(unknown)}")
    chunks = read_chunks(Path(settings.chunks_path))
    bm25 = BM25Index.build(chunks)
    systems: dict[str, Any] = {}
    dense = DenseIndex.load(Path(settings.dense_dir), chunks) if set(names) - {"bm25"} else None
    qindex = None
    if any(n.startswith("qdrant-") for n in names):
        from rag.qdrant_store import QdrantIndex, describe_target, open_client

        assert dense is not None
        vectors = np.stack([dense.vector(i) for i in range(len(dense))])
        try:
            qindex = QdrantIndex.open(open_client(settings), chunks, vectors)
        except (DenseUnavailable, RuntimeError) as e:
            raise RuntimeError(f"Qdrant unavailable in {describe_target(settings)}: {e}. Build it with: python -m rag.qdrant_index") from e
    embedder = Embedder(cache_dir=settings.model_cache_dir) if dense is not None else None

    def _hybrid(store, name, fuse=True):
        retriever = HybridRetriever(bm25, store, lambda: embedder, fuse=fuse, min_dense_score=settings.min_dense_score)
        retriever.load()
        if retriever.status()["retrieval"] != ("hybrid" if fuse else "dense"):
            raise RuntimeError(f"{name} retrieval did not start: {retriever.status()}")
        return retriever

    for name in names:
        if name == "bm25":
            systems[name] = bm25
        elif name == "dense":
            systems[name] = DenseRetriever(dense, embedder)
        elif name == "hybrid":
            systems[name] = _hybrid(dense, name)
        elif name == "served":
            # What the backend serves (RETRIEVAL=dense, P1e part 3): dense alone with the BM25
            # fallback, built by the same class. Over the numpy vectors here, because CI has no
            # Qdrant secrets; Qdrant Cloud and numpy rank identically on all dev questions.
            systems[name] = _hybrid(dense, name, fuse=False)
        elif name == "qdrant-dense":
            systems[name] = DenseRetriever(qindex, embedder)
        elif name == "qdrant-ours":
            systems[name] = _hybrid(qindex, name)
        elif name == "qdrant-hybrid":
            from rag.qdrant_store import QdrantHybrid
            from rag.sparse import SparseEmbedder

            fused = QdrantHybrid(qindex, embedder, SparseEmbedder(cache_dir=settings.model_cache_dir), min_dense_score=settings.min_dense_score)
            fused.load()
            if fused.status()["retrieval"] != "qdrant-hybrid":
                raise RuntimeError(f"qdrant-hybrid did not start: {fused.status()}")
            systems[name] = fused
    return systems


def _qdrant_versions(systems: dict[str, Any], settings) -> dict[str, str]:
    """Which Qdrant answered (local folder or host, never the key) and with what."""
    if not any(n.startswith("qdrant-") for n in systems):
        return {}
    from importlib.metadata import version

    from rag.qdrant_store import describe_target
    from rag.sparse import SPARSE_MODEL

    return {"qdrant_target": describe_target(settings), "qdrant_client": version("qdrant-client"), "sparse_model": SPARSE_MODEL}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read_corpus(settings) -> list:
    from rag.build_chunks import read_chunks

    return read_chunks(Path(settings.chunks_path))


def _fmt(ci: list[float]) -> str:
    mean, low, high = ci
    return f"{mean:.3f} [{low:.3f}, {high:.3f}]"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m evals.run_retrieval", description="Score retrievers on the golden set.")
    parser.add_argument("--items", type=Path, default=DEFAULT_ITEMS)
    parser.add_argument("--systems", default="bm25,dense,hybrid")
    parser.add_argument("--split", choices=("dev", "test", "all"), default="dev")
    parser.add_argument("--include-drafts", action="store_true")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--env-file", type=Path, help="read settings such as QDRANT_URL from this file (e.g. .env); the environment wins")
    args = parser.parse_args(argv)
    from rag.qdrant_index import load_env_file

    load_env_file(args.env_file)
    from rag.config import Settings

    from rag.build_chunks import chunk_digest
    from rag.embed import MODEL_NAME

    settings = Settings.from_env()
    chunks = _read_corpus(settings)
    all_items = read_items(args.items)
    problems = validate(all_items, corpus_sections(chunks)) + split_problems(all_items, DEV_ONLY_QUESTIONS)
    if problems:
        print("The golden set does not match the corpus; fix it before scoring:", *problems, sep="\n  ", file=sys.stderr)
        return 1
    items = [i for i in all_items if args.split == "all" or i.split == args.split]
    systems = served_systems(settings, args.systems.split(","))
    target = lambda ref: GoldTarget(ref.source, ref.anchor)  # noqa: E731
    results = {name: evaluate(r, items, target, include_drafts=args.include_drafts) for name, r in systems.items()}
    out = args.out or Path(f"evals/results/retrieval-{args.split}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "systems": results,
        "golden_digest": _sha256(args.items),
        "chunks_digest": chunk_digest(chunks),
        "settings": {"top_k": settings.top_k, "min_dense_score": settings.min_dense_score, "include_drafts": args.include_drafts, "embed_model": MODEL_NAME, **_qdrant_versions(systems, settings)},
    }
    out.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"{'system':8} {'n':>4}  {'recall@4':24} {'mrr@10':24} {'ndcg@10':24} multi-hop all_gold@10")
    for name, res in results.items():
        agg = res["aggregate"].get(args.split) or res["aggregate"].get("all")
        if not agg:
            continue
        a, mh = agg["all"], agg.get("multi-hop")
        print(f"{name:8} {a['n']:>4}  {_fmt(a['recall@4']):24} {_fmt(a['mrr@10']):24} {_fmt(a['ndcg@10']):24} {_fmt(mh['all_gold@10']) if mh else '-'}")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
