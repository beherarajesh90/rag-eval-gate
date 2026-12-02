# rag-eval-gate (planning folder)

Hybrid RAG over the FastAPI, Pydantic, and Starlette docs, with a human-calibrated LLM judge and a CI gate that blocks quality regressions. Free public demo plus a public `/evals` dashboard.

Status: planning only. No code yet.

## Documents

| File | Purpose |
|---|---|
| `PLAN.md` | Goals, confirmed decisions, phases with exit criteria, risks, verification |
| `docs/superpowers/specs/2026-12-02-rag-eval-gate-design.md` | Design doc: intent, approaches considered, constraints |
| `docs/ARCHITECTURE.md` | Components, repo layout, retrieval pipeline, data and index |
| `docs/EVAL_STRATEGY.md` | Golden set, metrics, ablations, judge calibration, CI gate |
| `docs/DEPLOYMENT.md` | Free-tier stack, safety checklist, deploy flow |
| `docs/TASKS.md` | Per-phase checklist |
| `docs/DECISIONS.md` | Decision log and open questions |

## Important

This folder sits inside the `D:\cheat sheets` git repository, which contains unrelated files. Do not publish that repository. The code will live in a nested repo at `rag-eval-gate/` inside this folder, with its own `.git` and its own public remote; the parent `.gitignore` must exclude it (`docs/DECISIONS.md`, D11). Check `git rev-parse --show-toplevel` before every commit or push.

## Results (to be filled in)

The README of the real repo will lead with the ablation table, judge calibration numbers, and CI gate history, each linked to the command that reproduces it.
