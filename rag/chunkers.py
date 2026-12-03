"""Chunking strategies behind one interface.

`heading` is the heading-aware chunker in `rag/chunk.py` (what the live demo serves).
The span-based strategies here ignore document structure on purpose, so the Lab and
the ablation can show what structure-aware chunking buys: each chunk's text is exactly
`doc.text[start:end]`. Sizes are approximate tokens (characters / 4).
"""

from __future__ import annotations

from bisect import bisect_right

from rag.chunk import chunk_document
from rag.document import Document
from rag.types import Chunk

LIVE_STRATEGIES: tuple[str, ...] = ("heading", "fixed", "recursive")
MIN_SIZE = 16


def chunk(doc: Document, strategy: str = "heading", *, size: int = 500, overlap: int = 0) -> list[Chunk]:
    """Chunk `doc` with a strategy that needs no model. Raises ValueError on bad parameters."""
    if strategy not in LIVE_STRATEGIES:
        raise ValueError(f"Unknown chunking strategy {strategy!r}; choose one of {', '.join(LIVE_STRATEGIES)}.")
    if size < MIN_SIZE:
        raise ValueError(f"Chunk size {size} is too small; use at least {MIN_SIZE} tokens.")
    if overlap < 0:
        raise ValueError(f"Overlap {overlap} is negative.")
    if overlap * 2 > size:
        raise ValueError(f"Overlap {overlap} is more than half the chunk size {size}.")
    if strategy == "heading":
        if overlap:
            raise ValueError("The heading strategy packs whole blocks and has no overlap; use fixed or recursive.")
        return chunk_document(doc, max_tokens=size)
    if strategy == "fixed":
        return chunk_fixed(doc, size=size, overlap=overlap)
    return chunk_recursive(doc, size=size, overlap=overlap)


class _ChunkMaker:
    """Builds span chunks: trims whitespace off the span and takes heading path, anchor
    and URL from the section that contains the chunk's start."""

    def __init__(self, doc: Document, strategy: str) -> None:
        self.doc = doc
        self.strategy = strategy
        self.starts = [s.start for s in doc.sections]
        self.chunks: list[Chunk] = []

    def add(self, start: int, end: int) -> None:
        text = self.doc.text
        while start < end and text[start].isspace():
            start += 1
        while end > start and text[end - 1].isspace():
            end -= 1
        if start >= end:
            return
        i = bisect_right(self.starts, start) - 1
        section = self.doc.sections[i] if i >= 0 else None
        anchor = section.anchor if section else ""
        self.chunks.append(
            Chunk(
                id=f"{self.doc.project}:{self.doc.source}#{self.strategy}-{len(self.chunks)}",
                project=self.doc.project,
                source=self.doc.source,
                heading_path=section.heading_path if section else (),
                anchor=anchor,
                url=f"{self.doc.url}#{anchor}" if anchor else self.doc.url,
                text=text[start:end],
                start=start,
                end=end,
            )
        )


def _skip_space(text: str, pos: int) -> int:
    while pos < len(text) and text[pos].isspace():
        pos += 1
    return pos


def chunk_fixed(doc: Document, *, size: int, overlap: int) -> list[Chunk]:
    """Windows of `4 * size` characters over the whole text, ending at whitespace where
    one falls in the window's second half (else a hard cut). With overlap, the next
    window starts `4 * overlap` characters before the previous end, at a word start."""
    text = doc.text
    n = len(text)
    limit, back = 4 * size, 4 * overlap
    maker = _ChunkMaker(doc, "fixed")
    pos = _skip_space(text, 0)
    while pos < n:
        end = min(pos + limit, n)
        if end < n:
            cut = end
            while cut > pos + limit // 2 and not text[cut].isspace():
                cut -= 1
            if text[cut].isspace():
                end = cut
        maker.add(pos, end)
        if end >= n:
            break
        nxt = end
        if back:
            nxt = end - back
            word = nxt
            while word < end and not text[word - 1].isspace():
                word += 1
            if word < end:
                nxt = word
        nxt = _skip_space(text, nxt)
        pos = nxt if nxt > pos else _skip_space(text, end)
    return maker.chunks


def chunk_recursive(doc: Document, *, size: int, overlap: int) -> list[Chunk]:
    raise NotImplementedError("recursive chunker: Task 3")
