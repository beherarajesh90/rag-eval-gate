"""A small summary of the committed retrieval results, for the public /evals page (P5).

The page imports `frontend/src/data/evals-summary.json` at build time, so it shows the
numbers of the deployed commit without reading megabytes of per-question results. Values are rounded to three
decimals (latency to 0.1 ms); every metric is [mean, low, high] of a 95% bootstrap interval.

Usage: python -m evals.summary          write frontend/src/data/evals-summary.json
       python -m evals.summary --check  exit 1 if the committed file is stale (CI)
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

from evals.judge.calibrate import agreement
from evals.judge.rubric import RUBRIC_VERSION
from evals.judge.schema import METRICS as JUDGE_METRICS
from evals.judge.schema import read_examples
from evals.metrics.stats import bootstrap_ci, paired_delta
from evals.smoke.gate import GATED, REPORTED
from rag.build_chunks import read_chunks
from rag.fetch_docs import FASTAPI_SHA

RESULTS = Path(__file__).resolve().parent / "results"
TARGET = RESULTS.parents[1] / "frontend" / "src" / "data" / "evals-summary.json"
# Shown in the site's sidebar on every page, so kept apart from the large summary.
CORPUS_TARGET = TARGET.with_name("corpus.json")
METRICS = ("recall@4", "mrr@10", "ndcg@10")
STAGES = ("dense", "sparse", "fusion", "rerank")
SERVED = "served"
ABLATION_REFERENCE = "heading"
EVALS = RESULTS.parent
JUDGE_MODEL = "gemini-3.1-flash-lite"
# File name per split of the judge's verdicts and of the two LLM labelers (rubric v2).
LABEL_FILES = {"judge": f"judge-{RUBRIC_VERSION}-{{}}-{JUDGE_MODEL}.json", "gemma": f"gemma-labels-{RUBRIC_VERSION}-{{}}.json",
               "deepseek": f"labels-{RUBRIC_VERSION}-deepseek-v4.1-flash-{{}}.json"}


def _r(x: Any) -> Any:
    if isinstance(x, list):
        return [_r(v) for v in x]
    if isinstance(x, dict):
        return {k: _r(v) for k, v in x.items()}
    return round(float(x), 3) if isinstance(x, (int, float)) else x


def _metrics(agg: dict[str, Any], names: tuple[str, ...] = METRICS) -> dict[str, Any]:
    return {m: _r(agg[m]) for m in names if m in agg}


def _bakeoff_row(name: str, row: dict[str, Any], vs_winner: dict[str, Any]) -> dict[str, Any]:
    if row.get("status") != "ok":
        reason = re.sub(r"(HTTP \d+: )\1+", r"\1", row.get("reason", ""))
        return {"name": name, "status": row.get("status", "not run"), "reason": reason}
    out = {"name": name, "status": "ok", **_metrics(row["evaluation"]["aggregate"]["dev"]["all"], ("recall@4", "mrr@10"))}
    if name in vs_winner:
        out["vs_winner"] = _r(vs_winner[name])
    latency = row.get("latency_ms") or {}
    if "p50" in latency:
        out["latency_p50_ms"] = round(float(latency["p50"]), 1)
        out["runtime"] = latency.get("runtime", "")
    return out


def _pick(pipeline: dict[str, str]) -> str:
    fusion = "dense alone" if pipeline.get("fusion") == "dense-only" else f"fused with {pipeline.get('sparse')}"
    rerank = "no reranker" if pipeline.get("rerank") in (None, "none") else f"reranked by {pipeline['rerank']}"
    return f"{pipeline.get('dense')}, {fusion}, {rerank}"


def _same_system_delta(ref: dict[str, Any] | None, row: dict[str, Any], metric: str = "recall@4") -> list[float] | None:
    """Paired recall@4 difference against the same retrieval system on heading chunks (answerable questions)."""
    if ref is None:
        return None
    answerable = lambda r: {q["id"]: q[metric] for q in r["per_question"] if q["category"] != "unanswerable"}  # noqa: E731
    a, b = answerable(ref), answerable(row)
    ids = sorted(set(a) & set(b))
    return _r(list(paired_delta([a[i] for i in ids], [b[i] for i in ids]))) if ids else None


PAIRS = (("served", "bm25"), ("hybrid", "bm25"), ("served", "hybrid"))  # first minus second


def _answerable(system: dict[str, Any], split: str) -> dict[str, dict[str, Any]]:
    return {q["id"]: q for q in system.get("per_question", []) if q.get("split") == split and "recall@4" in q}


def _paired_and_phrasing(systems: dict[str, Any], split: str) -> dict[str, Any]:
    """Paired differences between systems and recall@4 by question wording (doc or paraphrase),
    from the per-question rows; seed 0 like every other interval here. Empty without rows."""
    rows = {n: _answerable(s, split) for n, s in systems.items()}
    out: dict[str, Any] = {}
    paired = {}
    for a, b in PAIRS:
        if rows.get(a) and rows.get(b):
            ids = sorted(rows[a])
            paired[f"{a}-{b}"] = {m: _r(list(paired_delta([rows[b][i][m] for i in ids], [rows[a][i][m] for i in ids])))
                                  for m in METRICS}
    if paired:
        out["paired"] = paired
    by: dict[str, Any] = {}
    for name, qs in rows.items():
        for phrasing in sorted({q["phrasing"] for q in qs.values() if "phrasing" in q}):
            vals = [q["recall@4"] for q in qs.values() if q.get("phrasing") == phrasing]
            entry = by.setdefault(phrasing, {"n": len(vals), "systems": {}})
            entry["systems"][name] = _r(list(bootstrap_ci(vals)))
    if by:
        out["by_phrasing"] = by
    return out


def judge_summary(v0: Path = EVALS / "judge" / "v0") -> dict[str, Any]:
    """The judge against each LLM labeler over every answer (docs/judge-calibration.md). No human labels yet."""
    labels: dict[str, dict[str, Any]] = {}
    for who, pattern in LABEL_FILES.items():
        labels[who] = {}
        for split in ("dev", "test"):
            data = json.loads((v0 / pattern.format(split)).read_text(encoding="utf-8"))
            labels[who].update({v["id"]: v["labels"] for v in data["verdicts"] if v["labels"]})
    examples = [e for e in read_examples(v0 / "examples.jsonl") if all(e.id in labels[w] for w in labels)]
    ids = [e.id for e in examples]
    real = [e.id for e in examples if e.kind == "real"]  # answers the demo's generator really gave
    refs = ("gemma", "deepseek")
    rows = []
    for m in JUDGE_METRICS:
        column = {who: [labels[who][i][m] for i in ids] for who in labels}
        kappa, caught = {}, {}
        for ref in refs:
            a = agreement(column[ref], column["judge"])
            kappa[ref] = _r([a["kappa"], *a["kappa_ci"]])
            wrong = [i for i in ids if not labels[ref][i][m]]
            caught[ref] = [sum(not labels["judge"][i][m] for i in wrong), len(wrong)]
        rows.append({"metric": m, "kappa": kappa, "caught": caught,
                     "real_yes": {who: _r(sum(labels[who][i][m] for i in real) / len(real)) for who in labels}})
    return {"model": JUDGE_MODEL, "n": len(ids), "real_n": len(real), "metrics": rows}


def gate_summary(smoke_baseline: dict, demo: dict) -> dict[str, Any]:
    """What the pull-request gate compares against, and the deliberate bad change it failed."""
    answers = []
    for metric in (*GATED, *REPORTED):
        values = [r["metrics"][metric] for r in smoke_baseline["per_question"]
                  if r["status"] == "ok" and r["metrics"][metric] is not None]
        if values:
            answers.append({"metric": metric, "n": len(values), "value": _r(sum(values) / len(values)), "gated": metric in GATED})
    return {"threshold": max(GATED.values()), "answers": answers, "demo": demo}


def build(
    baseline: dict, bakeoff_dev: dict, bakeoff_test: dict, ablation: dict,
    judge: dict | None = None, gate: dict | None = None,
) -> dict[str, Any]:
    retrieval = {}
    for split in ("test", "dev"):
        systems = {n: s["aggregate"][split]["all"] for n, s in baseline["systems"].items() if split in s["aggregate"]}
        if systems:
            retrieval[split] = {"n": next(iter(systems.values()))["n"], "systems": {n: _metrics(a) for n, a in systems.items()}}
            multi = {n: s["aggregate"][split]["multi-hop"] for n, s in baseline["systems"].items()
                     if "all_gold@10" in s["aggregate"].get(split, {}).get("multi-hop", {})}
            if multi:
                retrieval[split]["multi_hop"] = {"n": next(iter(multi.values()))["n"], "systems": {n: _r(a["all_gold@10"]) for n, a in multi.items()}}
            retrieval[split].update(_paired_and_phrasing(baseline["systems"], split))
    stages = []
    for stage in STAGES:
        st = bakeoff_dev.get("stages", {}).get(stage)
        if not st or "rows" not in st:
            continue
        sel = st.get("selection") or {}
        stages.append({
            "stage": stage,
            "winner": sel.get("winner"),
            "cpu_winner": st.get("cpu_winner"),
            "rows": [_bakeoff_row(n, r, sel.get("vs_winner", {})) for n, r in st["rows"].items()],
        })
    confirm = None
    c = bakeoff_test.get("stages", {}).get("confirm")
    if c:
        confirm = {
            "pipeline": c["pipeline"],
            "pick": _pick(c["pipeline"]),
            "chosen": _metrics(c["rows"]["chosen"]["evaluation"]["aggregate"]["test"]["all"]),
            "served_before": _metrics(c["rows"]["served"]["evaluation"]["aggregate"]["test"]["all"]),
            "vs_served": _r(c["vs_served"]),
        }
    rows = ablation.get("rows", [])
    refs = {r["system"]: r for r in rows if r["config"] == ABLATION_REFERENCE}
    abl = [
        {"config": r["config"], "system": r["system"], "chunks": r["chunks"], **_metrics(r["aggregate"]["dev"]["all"], ("recall@4", "mrr@10")),
         "delta_recall@4": None if r["config"] == ABLATION_REFERENCE else _same_system_delta(refs.get(r["system"]), r)}
        for r in rows
    ]
    return {
        "golden_digest": baseline.get("golden_digest"),
        "chunks_digest": baseline.get("chunks_digest"),
        "served_system": SERVED,
        "served_label": "dense alone (bge-small) from Qdrant Cloud, BM25 as the fallback",
        "retrieval": retrieval,
        "bakeoff": {"stages": stages, "confirm": confirm},
        "ablation": abl,
    } | ({"judge": judge} if judge else {}) | ({"gate": gate} if gate else {})


def build_from_files(results: Path = RESULTS) -> dict[str, Any]:
    load = lambda name: json.loads((results / name).read_text(encoding="utf-8"))
    smoke = json.loads((results.parent / "smoke" / "baseline.json").read_text(encoding="utf-8"))
    return build(load("baseline.json"), load("bakeoff-dev.json"), load("bakeoff-test.json"), load("ablation-dev.json"),
                 judge=judge_summary(results.parent / "judge" / "v0"), gate=gate_summary(smoke, load("gate-demo.json")))


def corpus_summary() -> dict[str, Any]:
    """Which documents the deployed commit serves."""
    return {"commit": FASTAPI_SHA, "passages": len(read_chunks(RESULTS.parents[1] / "data" / "chunks.jsonl"))}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Write the results summary for the /evals page.")
    parser.add_argument("--check", action="store_true", help="exit 1 if the committed summary is stale")
    args = parser.parse_args(argv)
    outputs = {TARGET: build_from_files(), CORPUS_TARGET: corpus_summary()}
    for target, data in outputs.items():
        text = json.dumps(data, indent=1) + "\n"
        if args.check:
            if not target.exists() or target.read_text(encoding="utf-8") != text:
                print(f"frontend/src/data/{target.name} is stale: run python -m evals.summary and commit it", file=sys.stderr)
                return 1
            continue
        target.write_text(text, encoding="utf-8", newline="\n")
        print(f"wrote {target.name} ({len(text)} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
