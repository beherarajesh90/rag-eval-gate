"""Markdown loader: sections at #, ## and ### headings, never inside fenced code."""

from __future__ import annotations

import re
from pathlib import Path, PurePosixPath

from rag.document import Document, LoadReport, Section
from rag.loaders._syntax import AnchorRegistry, FenceTracker, slugify

# Both patterns avoid adjacent optional-whitespace groups, which backtrack
# quadratically on long runs of spaces; trailing whitespace is stripped in Python.
_HEADING = re.compile(r"^(#{1,3})\s+(.*)$")
# Heading ids: `{ #id }` (FastAPI) or `{#id}` (attr_list); any id characters except whitespace and `}`.
_EXPLICIT_ID = re.compile(r"\{\s*#([^\s{}]+)\s*\}")
# Front matter lines: blank, `key:`, list items, indented continuations. A `# heading` is not YAML.
_YAML_LINE = re.compile(r"^(\s*|[A-Za-z0-9_\"'][\w \"'.-]*:(\s.*)?|\s*-(\s.*)?|\s+\S.*)$")


def _trailing_id(text: str) -> re.Match[str] | None:
    """The `{#id}` at the very end of `text`, matched only from the last `{` (linear time)."""
    brace = text.rfind("{")
    return _EXPLICIT_ID.fullmatch(text, brace) if brace >= 0 else None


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
        elif not all(_YAML_LINE.match(line) for line in lines_fm[1:close]):
            pass  # a markdown rule (---) followed by content, not front matter
        else:
            text = "\n".join(lines_fm[close + 1 :]).lstrip("\n")
            dropped.append("front-matter")

    out: list[str] = []
    # (heading_path, anchor, level, start_offset, heading_line_length or None)
    marks: list[tuple[tuple[str, ...], str, int, int, int | None]] = [((), "", 0, 0, None)]
    stack: list[tuple[int, str]] = []
    anchors = AnchorRegistry()
    fences = FenceTracker()
    offset = 0
    title = ""

    lines = text.split("\n")
    for i, line in enumerate(lines):
        m = None if fences.feed(line) else _HEADING.match(line)
        if m:
            level = len(m.group(1))
            raw_title = m.group(2).rstrip()
            id_match = _trailing_id(raw_title)
            heading = (raw_title[: id_match.start()] if id_match else raw_title).strip()
            anchor = anchors.make(id_match.group(1) if id_match else slugify(heading))
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, heading))
            if id_match:
                stripped = line.rstrip()
                line = stripped[: stripped.rfind("{")].rstrip()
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
