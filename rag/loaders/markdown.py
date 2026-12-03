"""Markdown loader: sections at #, ## and ### headings, never inside fenced code."""

from __future__ import annotations

import re
from pathlib import Path, PurePosixPath

from rag.document import Document, LoadReport, Section
from rag.loaders._syntax import FenceTracker, slugify

_HEADING = re.compile(r"^(#{1,3})\s+(.*?)\s*$")
# Heading ids: `{ #id }` (FastAPI) or `{#id}` (attr_list); any id characters except whitespace and `}`.
_EXPLICIT_ID = re.compile(r"\s*\{\s*#([^\s}]+)\s*\}\s*$")


def load_markdown(
    raw: str,
    *,
    project: str,
    source: str,
    url: str,
    repo_root: Path | None = None,
    strip_front_matter: bool = False,
) -> Document:
    text = raw.replace("\r\n", "\n").replace("\r", "\n")
    if repo_root is not None:
        from rag.chunk import resolve_code_includes

        text = resolve_code_includes(text, repo_root)
    dropped: list[str] = []
    warnings: list[str] = []
    if strip_front_matter and text.startswith("---\n"):
        lines_fm = text.split("\n")
        close = next((i for i in range(1, len(lines_fm)) if lines_fm[i] == "---"), None)
        if close is None:
            warnings.append("front matter not closed; kept as text")
        else:
            text = "\n".join(lines_fm[close + 1 :]).lstrip("\n")
            dropped.append("front-matter")

    out: list[str] = []
    # (heading_path, anchor, level, start_offset, heading_line_length or None)
    marks: list[tuple[tuple[str, ...], str, int, int, int | None]] = [((), "", 0, 0, None)]
    stack: list[tuple[int, str]] = []
    seen: dict[str, int] = {}
    fences = FenceTracker()
    offset = 0
    title = ""

    lines = text.split("\n")
    for i, line in enumerate(lines):
        m = None if fences.feed(line) else _HEADING.match(line)
        if m:
            level = len(m.group(1))
            raw_title = m.group(2)
            id_match = _EXPLICIT_ID.search(raw_title)
            heading = _EXPLICIT_ID.sub("", raw_title).strip()
            base = id_match.group(1) if id_match else slugify(heading)
            dup = seen.get(base, 0)
            seen[base] = dup + 1
            anchor = base if dup == 0 else f"{base}_{dup}"
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, heading))
            line = _EXPLICIT_ID.sub("", line).rstrip() if id_match else line
            marks.append((tuple(t for _, t in stack), anchor, level, offset, len(line)))
            title = title or heading
        out.append(line)
        offset += len(line) + (1 if i < len(lines) - 1 else 0)

    doc_text = "\n".join(out)
    sections: list[Section] = []
    for n, (path, anchor, level, start, head_len) in enumerate(marks):
        end = marks[n + 1][3] if n + 1 < len(marks) else len(doc_text)
        if end == start:
            continue
        body_start = start if head_len is None else min(end, start + head_len + 1)
        sections.append(Section(path, anchor, level, start, end, body_start))

    return Document(
        project=project,
        source=source,
        url=url,
        title=title or PurePosixPath(source).stem,
        text=doc_text,
        sections=tuple(sections),
        report=LoadReport(loader="markdown", dropped=tuple(dropped), warnings=tuple(warnings)),
    )
