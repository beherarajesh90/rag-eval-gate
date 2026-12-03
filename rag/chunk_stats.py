"""What a chunking strategy did to a document: sizes, coverage, and structure it cut.

Used by `python -m rag.ingest`, the Lab's chunk view and the chunking ablation.
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass
from bisect import bisect_right
from itertools import accumulate

from rag.chunk import approx_tokens
from rag.document import Document
from rag.loaders._syntax import FenceTracker
from rag.types import Chunk


@dataclass(frozen=True)
class ChunkStats:
    count: int
    tokens_min: int
    tokens_median: float
    tokens_max: int
    # Share of non-whitespace section-body characters inside at least one chunk span.
    # Heading lines are left out: heading chunks repeat them as a prefix instead.
    coverage: float
    overlap_ratio: float  # span characters / covered characters; 1.0 means no overlap
    cross_section: int  # chunks whose span crosses a section boundary
    split_code_blocks: int | None  # fenced blocks not inside one chunk; None if not markdown
    split_tables: int | None  # tables not inside one chunk; None for PDF


def chunk_stats(doc: Document, chunks: list[Chunk]) -> ChunkStats:
    if any(c.start < 0 for c in chunks):
        raise ValueError("Chunk statistics need chunk spans; these chunks have none.")
    spans = sorted((c.start, c.end) for c in chunks)
    sizes = [approx_tokens(c.text) for c in chunks]

    text = doc.text
    body = bytearray(len(text))
    for section in doc.sections:
        body[section.body_start : section.end] = b"1" * (section.end - section.body_start)
    weights = [0, *accumulate(1 if body[i] and not ch.isspace() else 0 for i, ch in enumerate(text))]
    merged = _union(spans)
    covered_body = sum(weights[e] - weights[s] for s, e in merged)
    covered = sum(e - s for s, e in merged)
    total_body = weights[-1]

    boundaries = [s.start for s in doc.sections[1:]]
    cross = 0
    for s, e in spans:
        i = bisect_right(boundaries, s)
        cross += i < len(boundaries) and boundaries[i] < e

    loader = doc.report.loader
    code = _count_split(_fenced_blocks(text), spans) if loader == "markdown" else None
    tables = None if loader == "pdf" else _count_split(_tables(text, markdown=loader == "markdown"), spans)

    return ChunkStats(
        count=len(chunks),
        tokens_min=min(sizes, default=0),
        tokens_median=statistics.median(sizes) if sizes else 0,
        tokens_max=max(sizes, default=0),
        coverage=covered_body / total_body if total_body else 0.0,
        overlap_ratio=sum(e - s for s, e in spans) / covered if covered else 1.0,
        cross_section=cross,
        split_code_blocks=code,
        split_tables=tables,
    )


def _union(spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    merged: list[tuple[int, int]] = []
    for s, e in spans:
        if merged and s <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
    return merged


def _count_split(blocks: list[tuple[int, int]], spans: list[tuple[int, int]]) -> int:
    """Blocks not wholly inside a single chunk span. `spans` is sorted by start; a block
    fits some span iff the largest end among spans starting at or before it reaches it."""
    starts = [s for s, _ in spans]
    max_end = list(accumulate((e for _, e in spans), max))
    split = 0
    for bs, be in blocks:
        i = bisect_right(starts, bs) - 1
        split += i < 0 or max_end[i] < be
    return split


def _line_spans(text: str) -> list[tuple[int, int, str]]:
    out = []
    offset = 0
    for line in text.split("\n"):
        out.append((offset, offset + len(line), line))
        offset += len(line) + 1
    return out


def _fenced_blocks(text: str) -> list[tuple[int, int]]:
    blocks: list[tuple[int, int]] = []
    fences = FenceTracker()
    start = -1
    for line_start, line_end, line in _line_spans(text):
        if fences.feed(line):
            if start < 0:
                start = line_start
            if not fences.is_open:
                blocks.append((start, line_end))
                start = -1
    return blocks


def _tables(text: str, *, markdown: bool) -> list[tuple[int, int]]:
    """Runs of two or more table rows outside fenced code. Markdown rows start with `|`;
    the HTML loader writes rows as `a | b`."""
    tables: list[tuple[int, int]] = []
    run: list[tuple[int, int]] = []
    fences = FenceTracker()
    for line_start, line_end, line in [*_line_spans(text), (0, 0, "")]:
        in_fence = markdown and fences.feed(line)
        stripped = line.lstrip()
        is_row = not in_fence and (stripped.startswith("|") or (not markdown and " | " in line))
        if is_row:
            run.append((line_start, line_end))
            continue
        if len(run) >= 2:
            tables.append((run[0][0], run[-1][1]))
        run = []
    return tables
