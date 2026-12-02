---
title: rag-eval-gate
emoji: 📚
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
pinned: false
license: mit
short_description: RAG API over the FastAPI docs with cited answers
---

# rag-eval-gate API

Backend for a portfolio project: retrieval-augmented answers over the FastAPI documentation, with citations. `POST /query` streams Server-Sent Events; `GET /health` reports the index size.

Source code, evaluation, and the chat frontend: https://github.com/beherarajesh90/rag-eval-gate

Corpus: FastAPI documentation (MIT licence, text in `data/LICENSE-fastapi.txt`).
