"""Core data types shared across the pipeline."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Chunk:
    id: str
    project: str
    source: str  # repo-relative posix path
    heading_path: tuple[str, ...]
    anchor: str
    url: str  # fastapi.tiangolo.com page URL with the section anchor
    text: str


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float
    rank: int  # 1-based
