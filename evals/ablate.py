"""Chunking ablation: each chunking config x {bm25, dense, hybrid} on the golden set.

Usage: python -m evals.ablate [--split dev|test|all] [--include-drafts]
       [--out evals/results/ablation-<split>.json] [--cache .cache/embeddings.sqlite]

Every config re-chunks the fetched docs (data/raw/fastapi) with spans, so gold sections
are scored by span overlap. `heading` is the served chunker; each other row reports its
paired difference from heading/hybrid. Embeddings go through the sqlite cache.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from evals.embed_cache import DEFAULT_PATH, EmbeddingCache
from evals.golden.schema import GoldenItem, read_items
from evals.metrics.retrieval import GoldTarget
from evals.metrics.stats import paired_delta
from evals.run_retrieval import DEFAULT_ITEMS, DenseRetriever, evaluate
from rag.bm25 import BM25Index, index_text
from rag.chunk import chunk_document
from rag.chunkers import chunk
from rag.dense import DenseIndex
from rag.document import Document
from rag.hybrid import HybridRetriever
from rag.types import Chunk

RAW = Path("data/raw/fastapi")
BASELINE = ("heading", "hybrid")
DELTA_METRICS = ("recall@4", "mrr@10", "ndcg@10")
SYSTEMS = ("bm25", "dense", "hybrid")


@dataclass(frozen=True)
class Config:
    name: str
    strategy: str
    size: int = 500
    overlap: int = 0

    def chunks(self, doc: Document) -> list[Chunk]:
        if self.strategy == "heading":
            return chunk_document(doc)  # exactly the served chunker
        return chunk(doc, self.strategy, size=self.size, overlap=self.overlap)


CONFIGS: tuple[Config, ...] = (
    Config("heading", "heading"),
    Config("fixed-256", "fixed", 256, 32),
    Config("fixed-512", "fixed", 512, 32),
    Config("recursive-256", "recursive", 256, 32),
    Config("recursive-512", "recursive", 512, 32),
)


def section_targets(docs: list[Document]) -> dict[tuple[str, str], GoldTarget]:
    """Gold targets with section spans; the first section wins if an anchor repeats."""
    out: dict[tuple[str, str], GoldTarget] = {}
    for doc in docs:
        for s in doc.sections:
            out.setdefault((doc.source, s.anchor), GoldTarget(doc.source, s.anchor, s.start, s.end))
    return out


class _QueryMemo:
    """Embeds each question once across configs; documents pass straight through."""

    def __init__(self, embedder: Any) -> None:
        self._embedder, self._queries = embedder, {}

    def embed_documents(self, texts: list[str]):
        return self._embedder.embed_documents(texts)

    def embed_query(self, text: str):
        if text not in self._queries:
            self._queries[text] = self._embedder.embed_query(text)
        return self._queries[text]


def run_ablation(
    docs: list[Document],
    items: list[GoldenItem],
    embedder: Any,
    cache: EmbeddingCache,
    *,
    configs: tuple[Config, ...] = CONFIGS,
    include_drafts: bool = False,
    min_dense_score: float | None = None,
) -> dict[str, Any]:
    targets = section_targets(docs)
    unknown = [f"{it.id}: {g}" for it in items for g in it.gold if (g.source, g.anchor) not in targets]
    if unknown:
        raise ValueError("gold sections missing from the loaded docs: " + "; ".join(unknown))
    target = lambda ref: targets[(ref.source, ref.anchor)]  # noqa: E731
    memo = _QueryMemo(embedder)
    rows: list[dict[str, Any]] = []
    for cfg in configs:
        chunks = [c for doc in docs for c in cfg.chunks(doc)]
        bm25 = BM25Index.build(chunks)
        dense = DenseIndex(cache.embed([index_text(c) for c in chunks], embedder.embed_documents), chunks)
        kwargs = {} if min_dense_score is None else {"min_dense_score": min_dense_score}
        hybrid = HybridRetriever(bm25, dense, lambda: memo, **kwargs)
        hybrid.load()
        if hybrid.status()["retrieval"] != "hybrid":
            raise RuntimeError(f"{cfg.name}: hybrid retrieval did not start: {hybrid.status()}")
        systems = {"bm25": bm25, "dense": DenseRetriever(dense, memo), "hybrid": hybrid}
        for name in SYSTEMS:
            result = evaluate(systems[name], items, target, include_drafts=include_drafts)
            rows.append({"config": cfg.name, "system": name, "chunks": len(chunks), **result})
    base = next(r for r in rows if (r["config"], r["system"]) == BASELINE)
    base_q = {q["id"]: q for q in base["per_question"] if q["category"] != "unanswerable"}
    for row in rows:
        if row is base:
            continue
        mine = {q["id"]: q for q in row["per_question"] if q["category"] != "unanswerable"}
        ids = sorted(set(base_q) & set(mine))
        if ids:
            row["delta"] = {m: list(paired_delta([base_q[i][m] for i in ids], [mine[i][m] for i in ids])) for m in DELTA_METRICS}
    return {"rows": rows}


def _fmt(ci: list[float], signed: bool = False) -> str:
    f = "{:+.3f}" if signed else "{:.3f}"
    return f"{f.format(ci[0])} [{f.format(ci[1])}, {f.format(ci[2])}]"


def table(result: dict[str, Any], split: str) -> str:
    lines = [
        "| config | system | chunks | recall@4 | MRR@10 | nDCG@10 | recall@4 vs heading/hybrid |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in result["rows"]:
        agg = r["aggregate"].get(split, r["aggregate"].get("all", {})).get("all")
        if not agg:
            continue
        delta = _fmt(r["delta"]["recall@4"], signed=True) if "delta" in r else "baseline"
        lines.append(f"| {r['config']} | {r['system']} | {r['chunks']} | {_fmt(agg['recall@4'])} | {_fmt(agg['mrr@10'])} | {_fmt(agg['ndcg@10'])} | {delta} |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m evals.ablate", description="Chunking ablation on the golden set.")
    parser.add_argument("--items", type=Path, default=DEFAULT_ITEMS)
    parser.add_argument("--split", choices=("dev", "test", "all"), default="dev")
    parser.add_argument("--include-drafts", action="store_true")
    parser.add_argument("--raw", type=Path, default=RAW)
    parser.add_argument("--cache", type=Path, default=DEFAULT_PATH)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    if not args.raw.is_dir():
        print(f"{args.raw} not found: fetch the docs first (python -m rag.fetch_docs).", file=sys.stderr)
        return 2
    from rag.build_chunks import chunk_digest, load_documents, read_chunks
    from rag.config import Settings
    from rag.embed import MODEL_NAME, Embedder

    settings = Settings.from_env()
    began = time.time()
    docs = load_documents(args.raw, "fastapi")
    items = [i for i in read_items(args.items) if args.split == "all" or i.split == args.split]
    cache = EmbeddingCache(args.cache, f"fastembed:{MODEL_NAME}")
    embedder = Embedder(cache_dir=settings.model_cache_dir, threads=None)
    try:
        result = run_ablation(docs, items, embedder, cache, include_drafts=args.include_drafts, min_dense_score=settings.min_dense_score)
    except ValueError as e:
        print(e, file=sys.stderr)
        return 1
    served = chunk_digest(read_chunks(Path(settings.chunks_path)))
    rebuilt = chunk_digest(c for doc in docs for c in chunk_document(doc))
    result.update(
        golden_digest=hashlib.sha256(args.items.read_bytes()).hexdigest(),
        heading_matches_served=served == rebuilt,
        settings={"split": args.split, "include_drafts": args.include_drafts, "model": MODEL_NAME, "min_dense_score": settings.min_dense_score},
        configs=[vars(c) for c in CONFIGS],
    )
    out = args.out or Path(f"evals/results/ablation-{args.split}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(table(result, args.split))
    if not result["heading_matches_served"]:
        print("Warning: heading chunks rebuilt from data/raw differ from data/chunks.jsonl.")
    print(f"wrote {out} in {time.time() - began:.0f} s; cache holds {len(cache)} vectors")
    cache.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
