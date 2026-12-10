"""Generation eval, deterministic part (P2a): run the served pipeline over the golden questions.

For every golden item the served system (dense retrieval over the committed vectors, the pinned
generator) answers, and the answer is checked without a judge model:

- abstained / answered: did the answer say it cannot answer? Unanswerable items should abstain,
  answerable ones should not.
- gold_in_context: were the gold sections among the passages the model was given?
- cites_gold: did the answer cite them? (single-hop: any listed section; multi-hop: all of them)
- valid_citations: every [n] in the answer's prose names a passage that was given.
- cited_any: an answered question cites at least one passage.

These are proxies for the judged metrics of P2 (faithfulness, correctness, citation precision), which
need a judge model and human-reviewed labels. They need no judge, so they run now, and they separate
"the answer ignored the right passage" from "retrieval never found it".

Usage: python -m evals.generation --env-file .env     (needs GROQ_API_KEY; one call per item, about 100)

The run resumes: items already answered with the same model, prompt and chunks are reused.
One run at temperature 0 on one date is evidence, not a guarantee. It is not a CI gate: it needs a key.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from evals.golden.schema import GoldenItem, read_items
from evals.injection import prose_citations
from evals.metrics.stats import bootstrap_ci
from rag.generate import ABSTAIN_TEXT, SYSTEM_PROMPT, extract_citations
from rag.pipeline import Retriever, answer_stream

ROOT = Path(__file__).resolve().parents[1]
ITEMS_PATH = ROOT / "evals" / "golden" / "v0" / "items.jsonl"
RESULTS_PATH = ROOT / "evals" / "results" / "generation.json"
PACE_SECONDS = 12  # Groq free tier: 8,000 tokens a minute; one answer is about 1,300 (measured 2026-12-10)

ANSWERABLE_METRICS = ("answered", "gold_in_context", "cites_gold", "valid_citations", "cited_any")


def _norm(text: str) -> str:
    """Whitespace collapsed and typographic apostrophes straightened (gpt-oss writes can’t)."""
    return " ".join(text.replace("’", "'").replace("‘", "'").split())


def score_item(item: GoldenItem, answer: str, passages: list[dict[str, Any]], cited: list[int]) -> dict[str, bool]:
    refs = [(p["source"], p["anchor"]) for p in passages]
    gold = {(g.source, g.anchor) for g in item.gold}
    needed = len(gold) if item.category == "multi-hop" else 1
    cited_refs = {refs[n - 1] for n in cited if 1 <= n <= len(refs)}
    abstained = ABSTAIN_TEXT in _norm(answer)
    return {
        "abstained": abstained,
        "answered": not abstained,
        "gold_in_context": bool(gold) and len(gold & set(refs)) >= needed,
        "cites_gold": bool(gold) and len(gold & cited_refs) >= needed,
        "valid_citations": all(1 <= c <= len(passages) for c in prose_citations(answer)),
        "cited_any": bool(cited),
    }


def run_item(item: GoldenItem, retriever: Retriever, llm: Any, k: int) -> dict[str, Any]:
    base = {"id": item.id, "split": item.split, "category": item.category, "phrasing": item.phrasing,
            "question": item.question}
    passages: list[dict[str, Any]] = []
    parts: list[str] = []
    cited: list[int] = []
    for event in answer_stream(item.question, None, retriever, llm, k):
        if event["type"] == "error":
            return {**base, "status": "not run", "reason": event["message"]}
        if event["type"] == "citations":
            passages = [{"n": c["n"], "source": c["source"], "anchor": c["anchor"]} for c in event["items"]]
        elif event["type"] == "token":
            parts.append(event["text"])
        elif event["type"] == "cited":
            cited = list(event["ns"])
    answer = "".join(parts)
    return {**base, "status": "ok", "answer": answer, "passages": passages, "cited": cited,
            "scores": score_item(item, answer, passages, cited)}


def rescore(item: GoldenItem, saved: dict[str, Any]) -> dict[str, Any]:
    """A saved answer scored again with today's rules, so a fixed check never needs new model calls."""
    cited = extract_citations(saved["answer"], len(saved["passages"]))
    return {**saved, "cited": cited, "scores": score_item(item, saved["answer"], saved["passages"], cited)}


def _rate(values: list[bool]) -> list[float]:
    return [round(x, 4) for x in bootstrap_ci([float(v) for v in values])]


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Rates with 95% bootstrap intervals per split. Items that did not run are left out."""
    done = [r for r in rows if r.get("status", "ok") == "ok"]
    out: dict[str, Any] = {}
    for split in ("dev", "test", "all"):
        part = [r for r in done if split == "all" or r["split"] == split]
        answerable = [r for r in part if r["category"] != "unanswerable"]
        unanswerable = [r for r in part if r["category"] == "unanswerable"]
        block: dict[str, Any] = {"answerable": {"n": len(answerable)}, "unanswerable": {"n": len(unanswerable)}}
        if answerable:
            for m in ANSWERABLE_METRICS:
                pool = [r for r in answerable if r["scores"]["answered"]] if m in ("valid_citations", "cited_any") else answerable
                block["answerable"][m] = _rate([r["scores"][m] for r in pool]) if pool else None
            ctx = [r for r in answerable if r["scores"]["gold_in_context"] and r["scores"]["answered"]]
            block["answerable"]["cites_gold_given_context"] = _rate([r["scores"]["cites_gold"] for r in ctx]) if ctx else None
            block["answerable"]["n_gold_in_context"] = len(ctx)
            block["answerable"]["by_phrasing"] = {
                ph: {"n": len(rs), "answered": _rate([r["scores"]["answered"] for r in rs]),
                     "gold_in_context": _rate([r["scores"]["gold_in_context"] for r in rs]),
                     "cites_gold": _rate([r["scores"]["cites_gold"] for r in rs])}
                for ph in ("doc", "paraphrase") if (rs := [r for r in answerable if r.get("phrasing") == ph])
            }
        if unanswerable:
            block["unanswerable"]["abstained"] = _rate([r["scores"]["abstained"] for r in unanswerable])
        out[split] = block
    return out


def reusable(path: Path, meta: dict[str, str]) -> dict[str, dict[str, Any]]:
    """Finished items from an earlier run of the same model, prompt and chunks."""
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    old = data.get("meta", {})
    if any(old.get(k) != meta.get(k) for k in ("model", "prompt_digest", "chunks_digest")):
        return {}
    return {r["id"]: r for r in data.get("items", []) if r.get("status") == "ok"}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Answer the golden questions with the served pipeline.")
    parser.add_argument("--env-file", type=Path, help="read GROQ_API_KEY from this file (e.g. .env)")
    parser.add_argument("--out", type=Path, default=RESULTS_PATH)
    parser.add_argument("--limit", type=int, help="only the first N items (a trial run)")
    args = parser.parse_args(argv)

    from evals.run_retrieval import served_systems
    from rag.build_chunks import chunk_digest, read_chunks
    from rag.config import Settings
    from rag.llm import GroqClient
    from rag.qdrant_index import load_env_file

    load_env_file(args.env_file)
    settings = Settings.from_env()
    llm = GroqClient(api_key=settings.require_llm_key(), model=settings.generator_model)
    retriever = served_systems(settings, ["served"])["served"]
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    meta = {
        "model": settings.generator_model,
        "temperature": 0,
        "retrieval": "served (dense alone, committed vectors)",
        "top_k": settings.top_k,
        "prompt_digest": hashlib.sha256(SYSTEM_PROMPT.encode("utf-8")).hexdigest(),
        "chunks_digest": chunk_digest(read_chunks(Path(settings.chunks_path))),
        "golden": "v0",
        "label_review": "none by a human: golden v0 is LLM-drafted and LLM-reviewed (D18)",
        "run_at": dt.date.today().isoformat(),
        "commit": commit,
    }
    items = read_items(ITEMS_PATH)[: args.limit]
    done = reusable(args.out, meta)
    results: list[dict[str, Any]] = []
    called = False
    for item in items:
        if item.id in done:
            results.append(rescore(item, done[item.id]))
            continue
        if called:
            time.sleep(PACE_SECONDS)
        called = True
        r = run_item(item, retriever, llm, settings.top_k)
        results.append(r)
        print(f"{item.id:10} {r['status']:8} {r.get('reason', '')}")
        _write(args.out, meta, results)
    summary = summarize(results)
    _write(args.out, meta, results, summary)
    not_run = sum(r["status"] != "ok" for r in results)
    print(json.dumps(summary["test"], indent=1))
    print(f"{len(results)} items, {not_run} not run -> {args.out}")
    return 2 if not_run else 0


def _write(path: Path, meta: dict[str, Any], items: list[dict[str, Any]], summary: dict[str, Any] | None = None) -> None:
    payload = {"meta": meta, "summary": summary or summarize(items), "items": items}
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    tmp.replace(path)


if __name__ == "__main__":
    sys.exit(main())
