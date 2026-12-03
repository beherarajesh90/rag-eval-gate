"""PDF loader: one section per page, headings from the PDF outline (bookmarks).

Pages link as `file.pdf#page=N`, which browsers open at that page. Repeated header
and footer lines (running titles, "Page 3 of 9") are removed so they do not pollute
every chunk.
"""

from __future__ import annotations

import io
import math
import re
from pathlib import PurePosixPath

from pypdf import PdfReader
from pypdf.errors import DependencyError

from rag.document import Document, LoadError, LoadReport, Section

NO_TEXT_WARNING = "no text layer: the PDF may be scanned images; OCR is not supported yet"
_DIGITS = re.compile(r"\d+")
_MIN_PAGES_FOR_REPEATS = 4


def load_pdf(data: bytes, *, project: str, source: str, url: str) -> Document:
    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            try:
                opened = reader.decrypt("")
            except DependencyError as e:
                raise LoadError("This PDF uses encryption that this server cannot open.") from e
            if not opened:
                raise LoadError("This PDF needs a password to open.")
        page_texts = [page.extract_text() or "" for page in reader.pages]
        outline = _outline_entries(reader)
        meta_title = (reader.metadata.title or "") if reader.metadata else ""
    except LoadError:
        raise
    except Exception as e:  # pypdf raises many types on malformed input
        raise LoadError(f"Could not read this PDF ({type(e).__name__}).") from e

    pages = [[line.rstrip() for line in t.splitlines()] for t in page_texts]
    pages, dropped = _remove_repeated_lines(pages)

    paths = _heading_paths(len(pages), outline)
    pieces: list[tuple[int, str]] = []
    for n, lines in enumerate(pages, start=1):
        body = "\n".join(lines).strip()
        if body:
            pieces.append((n, body))

    sections: list[Section] = []
    text_parts: list[str] = []
    offset = 0
    for i, (n, body) in enumerate(pieces):
        piece = body + ("\n\n" if i < len(pieces) - 1 else "\n")
        path, level = paths[n - 1]
        sections.append(Section(path, f"page={n}", level, offset, offset + len(piece), offset, page=n))
        text_parts.append(piece)
        offset += len(piece)

    warnings = () if pieces else (NO_TEXT_WARNING,)
    title = meta_title.strip()
    if not title or title.lower() == "untitled":
        # Not the first outline entry: it is often "Introduction", not the document title.
        title = PurePosixPath(source).stem
    return Document(
        project=project,
        source=source,
        url=url,
        title=title,
        text="".join(text_parts),
        sections=tuple(sections),
        report=LoadReport(loader="pdf", dropped=tuple(dropped), warnings=warnings),
    )


def _outline_entries(reader: PdfReader) -> list[tuple[int, int, str]]:
    """(0-based page, depth, title) in document order; empty if the PDF has no outline."""
    entries: list[tuple[int, int, str]] = []

    def walk(items: list, depth: int) -> None:
        for item in items:
            if isinstance(item, list):
                walk(item, depth + 1)
                continue
            page = reader.get_destination_page_number(item)
            title = str(getattr(item, "title", "") or "").strip()
            if page is not None and page >= 0 and title:
                entries.append((page, depth, title))

    try:
        walk(reader.outline, 0)
    except Exception:  # a broken outline should not block the text
        return []
    return entries


def _heading_paths(page_count: int, outline: list[tuple[int, int, str]]) -> list[tuple[tuple[str, ...], int]]:
    """Heading path and level for each page: the outline entries in force on that page."""
    result: list[tuple[tuple[str, ...], int]] = []
    stack: list[tuple[int, str]] = []
    k = 0
    for p in range(page_count):
        while k < len(outline) and outline[k][0] <= p:
            _, depth, title = outline[k]
            while stack and stack[-1][0] >= depth:
                stack.pop()
            stack.append((depth, title))
            k += 1
        if stack:
            result.append((tuple(t for _, t in stack), len(stack)))
        else:
            result.append(((f"Page {p + 1}",), 1))
    return result


def _remove_repeated_lines(pages: list[list[str]]) -> tuple[list[list[str]], list[str]]:
    """Drop a first or last line repeated (digits ignored) on at least half the text pages."""
    texted = [i for i, lines in enumerate(pages) if any(line.strip() for line in lines)]
    if len(texted) < _MIN_PAGES_FOR_REPEATS:
        return pages, []
    needed = math.ceil(len(texted) / 2)
    pages = [[line for line in lines if line.strip()] for lines in pages]
    dropped: list[str] = []
    for kind, pick in (("header", 0), ("footer", -1)):
        counts: dict[str, int] = {}
        for i in texted:
            if len(pages[i]) >= 2:
                key = _DIGITS.sub("#", pages[i][pick].strip())
                counts[key] = counts.get(key, 0) + 1
        for key, count in counts.items():
            if count >= needed:
                for i in texted:
                    if len(pages[i]) >= 2 and _DIGITS.sub("#", pages[i][pick].strip()) == key:
                        pages[i].pop(pick)
                dropped.append(f"{kind}:{key}")
    return pages, dropped
