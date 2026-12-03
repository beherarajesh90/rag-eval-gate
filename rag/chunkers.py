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


RECURSIVE_SEPARATORS: tuple[str, ...] = ("\n\n", "\n", ". ", " ")


def _split_spans(text: str, start: int, end: int, limit: int, seps: tuple[str, ...]) -> list[tuple[int, int]]:
    """Contiguous pieces of `text[start:end]`, each at most `limit` characters. Splits at
    the first separator present (kept with the piece before it), recursing into pieces
    still too long with the remaining separators, then cuts by characters."""
    if end - start <= limit:
        return [(start, end)]
    for k, sep in enumerate(seps):
        idx = text.find(sep, start, end)
        if idx < 0:
            continue
        pieces: list[tuple[int, int]] = []
        s = start
        while idx >= 0:
            cut = idx + len(sep)
            pieces.append((s, cut))
            s = cut
            idx = text.find(sep, s, end)
        if s < end:
            pieces.append((s, end))
        out: list[tuple[int, int]] = []
        for a, b in pieces:
            if b - a <= limit:
                out.append((a, b))
            else:
                out.extend(_split_spans(text, a, b, limit, seps[k + 1 :]))
        return out
    return [(i, min(i + limit, end)) for i in range(start, end, limit)]


def chunk_recursive(doc: Document, *, size: int, overlap: int) -> list[Chunk]:
    """Split on paragraphs, then lines, then sentences, then words, then characters, and
    merge neighboring pieces up to the size. With overlap, a chunk starts with trailing
    pieces of the previous chunk that total at most `4 * overlap` characters."""
    text = doc.text
    limit, back = 4 * size, 4 * overlap
    maker = _ChunkMaker(doc, "recursive")
    pieces = _split_spans(text, 0, len(text), limit, RECURSIVE_SEPARATORS)
    if not pieces:
        return []
    first = 0
    for i in range(1, len(pieces)):
        if pieces[i][1] - pieces[first][0] <= limit:
            continue
        prev_end = pieces[i - 1][1]
        maker.add(pieces[first][0], prev_end)
        j = i
        while j - 1 > first and prev_end - pieces[j - 1][0] <= back and pieces[i][1] - pieces[j - 1][0] <= limit:
            j -= 1
        first = j
    maker.add(pieces[first][0], pieces[-1][1])
    return maker.chunks
