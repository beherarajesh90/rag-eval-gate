"""BM25 retrieval over chunks (bm25s with English stopwords and Snowball stemming)."""

from __future__ import annotations

import re
from pathlib import Path

import bm25s
import numpy as np
import Stemmer
from bm25s.stopwords import STOPWORDS_EN

from rag.build_chunks import read_chunks, write_chunks
from rag.types import Chunk, Hit

_WORD = re.compile(r"(?u)\b\w\w+\b")
_STOP = frozenset(STOPWORDS_EN)
_STEMMER = Stemmer.Stemmer("english")


def tokenize(text: str) -> list[str]:
    words = [w for w in _WORD.findall(text.lower()) if w not in _STOP]
    return _STEMMER.stemWords(words)


class BM25Index:
    def __init__(self, retriever: bm25s.BM25, chunks: list[Chunk]) -> None:
        self._retriever = retriever
        self._chunks = chunks

    def __len__(self) -> int:
        return len(self._chunks)

    @classmethod
    def build(cls, chunks: list[Chunk]) -> BM25Index:
        retriever = bm25s.BM25()
        retriever.index([tokenize(c.text) for c in chunks], show_progress=False)
        return cls(retriever, list(chunks))

    def search(self, query: str, k: int, project: str | None = None) -> list[Hit]:
        """Top-k hits with score > 0. The project filter applies before truncation."""
        vocab = self._retriever.vocab_dict
        terms = [t for t in tokenize(query) if t in vocab]
        if not terms or k <= 0:
            return []
        scores = self._retriever.get_scores(terms)
        hits: list[Hit] = []
        for i in np.argsort(-scores, kind="stable"):
            score = float(scores[i])
            if score <= 0:
                break
            chunk = self._chunks[i]
            if project is not None and chunk.project != project:
                continue
            hits.append(Hit(chunk=chunk, score=score, rank=len(hits) + 1))
            if len(hits) == k:
                break
        return hits

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        self._retriever.save(str(directory), show_progress=False)
        write_chunks(self._chunks, directory / "chunks.jsonl")

    @classmethod
    def load(cls, directory: Path) -> BM25Index:
        retriever = bm25s.BM25.load(str(directory), show_progress=False)
        return cls(retriever, read_chunks(directory / "chunks.jsonl"))
