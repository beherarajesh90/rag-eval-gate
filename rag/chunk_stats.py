"""What a chunking strategy did to a document: sizes, coverage, and structure it cut.

Used by `python -m rag.ingest`, the Lab's chunk view and the chunking ablation.
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass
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
    coverage: float  # share of non-whitespace characters inside at least one chunk span
    overlap_ratio: float  # span characters / covered characters; 1.0 means no overlap
    cross_section: int  # chunks whose span crosses a section boundary
    split_code_blocks: int | None  # fenced blocks not inside one chunk; None if not markdown
    split_tables: int | None  # tables not inside one chunk; None for PDF


def chunk_stats(doc: Document, chunks: list[Chunk]) -> ChunkStats:
    if any(c.start < 0 for c in chunks):
        raise ValueError("Chunk statistics need chunk spans; these chunks have none.")
    spans = sorted((c.start, c.end) for c in chunks)
    sizes = [approx_tokens(c.text) for c in chunks]

    nonspace = [0, *accumulate(0 if ch.isspace() else 1 for ch in doc.text)]
    merged = _union(spans)
    covered_nonspace = sum(nonspace[e] - nonspace[s] for s, e in merged)
    covered = sum(e - s for s, e in merged)
    total_nonspace = nonspace[-1]

    boundaries = [s.start for s in doc.sections[1:]]
    cross = sum(any(s < b < e for b in boundaries) for s, e in spans)

    loader = doc.report.loader
    code = _count_split(_fenced_blocks(doc.text), spans) if loader == "markdown" else None
    tables = None if loader == "pdf" else _count_split(_tables(doc.text), spans)

    return ChunkStats(
        count=len(chunks),
        tokens_min=min(sizes, default=0),
        tokens_median=statistics.median(sizes) if sizes else 0,
        tokens_max=max(sizes, default=0),
        coverage=covered_nonspace / total_nonspace if total_nonspace else 0.0,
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
    """Blocks not wholly inside a single chunk span."""
    return sum(not any(s <= bs and be <= e for s, e in spans) for bs, be in blocks)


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


def _is_table_row(line: str) -> bool:
    return line.lstrip().startswith("|") or " | " in line


def _tables(text: str) -> list[tuple[int, int]]:
    """Runs of two or more table rows: markdown `| a | b |` or the HTML loader's `a | b`."""
    tables: list[tuple[int, int]] = []
    run: list[tuple[int, int]] = []
    for line_start, line_end, line in [*_line_spans(text), (0, 0, "")]:
        if line and _is_table_row(line):
            run.append((line_start, line_end))
            continue
        if len(run) >= 2:
            tables.append((run[0][0], run[-1][1]))
        run = []
    return tables
