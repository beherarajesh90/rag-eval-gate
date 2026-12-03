"""The loader interface: every loader turns its input into a `Document`.

Chunkers, indexes and the Ingestion Lab work only on this model, so they do not
depend on the input format (D14).
"""

from __future__ import annotations

from dataclasses import dataclass


class LoadError(ValueError):
    """Input a loader cannot read; the message is safe to show to a user."""


@dataclass(frozen=True)
class Section:
    heading_path: tuple[str, ...]
    anchor: str
    level: int  # 0 for content before the first heading
    start: int  # Document.text[start:end] is the whole section
    end: int
    body_start: int  # Document.text[body_start:end] is the body, after any heading line
    page: int | None = None  # 1-based, for paged formats


@dataclass(frozen=True)
class LoadReport:
    loader: str
    dropped: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class Document:
    project: str
    source: str
    url: str
    title: str
    text: str
    sections: tuple[Section, ...]  # ordered, non-overlapping, together covering `text`
    report: LoadReport
