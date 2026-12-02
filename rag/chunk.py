"""Heading-aware markdown chunking for the FastAPI docs.

Word count (`len(text.split())`) approximates tokens; chunk size is tuned by ablation in P1.
"""

from __future__ import annotations

import re
from pathlib import Path

from rag.types import Chunk

# Include directives seen in the FastAPI docs (paths are relative to docs/en/):
#   {* ../../docs_src/first_steps/tutorial001.py hl[1] *}
#   {!> ../../docs_src/generate_clients/tutorial004.js!}
#   {!../../docs_src/templates/templates/item.html!}
_STAR_INCLUDE = re.compile(r"\{\*\s*(\S+)[^}]*?\*\}")
_BANG_INCLUDE = re.compile(r"\{!>?\s*([^!]+?)\s*!\}")
_LANG_BY_SUFFIX = {".py": "python", ".js": "javascript", ".ts": "typescript", ".html": "html", ".json": "json"}

_HEADING = re.compile(r"^(#{1,3})\s+(.*?)\s*$")
_EXPLICIT_ID = re.compile(r"\s*\{\s*#([\w-]+)\s*\}\s*$")
_FENCE = re.compile(r"^\s*(```|~~~)")


def slugify(heading: str) -> str:
    """Python-Markdown toc style: drop punctuation, lowercase, spaces/hyphen runs to one hyphen."""
    value = re.sub(r"[^\w\s-]", "", heading).strip().lower()
    return re.sub(r"[-\s]+", "-", value)


def resolve_code_includes(text: str, repo_root: Path) -> str:
    """Replace include directives with fenced code blocks of the referenced files.

    Paths resolve against `repo_root/docs/en`. A target that is missing or outside
    `repo_root` becomes a `[missing code: <path>]` marker.
    """
    base = repo_root / "docs" / "en"
    root = repo_root.resolve()

    def inline(match: re.Match[str]) -> str:
        rel = match.group(1)
        target = (base / rel).resolve()
        if not target.is_relative_to(root) or not target.is_file():
            return f"[missing code: {rel}]"
        code = target.read_text(encoding="utf-8").rstrip("\n")
        lang = _LANG_BY_SUFFIX.get(target.suffix, "")
        return f"```{lang}\n{code}\n```"

    return _BANG_INCLUDE.sub(inline, _STAR_INCLUDE.sub(inline, text))


def _blocks(lines: list[str]) -> list[str]:
    """Split body lines into blank-line separated blocks; a fenced code block is never split here."""
    blocks: list[str] = []
    current: list[str] = []
    in_fence = False
    for line in lines:
        if _FENCE.match(line):
            in_fence = not in_fence
        if not in_fence and not line.strip():
            if current:
                blocks.append("\n".join(current))
                current = []
            continue
        current.append(line)
    if current:
        blocks.append("\n".join(current))
    return blocks


def _split_long(block: str, budget: int) -> list[str]:
    """Split one block over `budget` words by lines, then by words for any single huge line."""
    pieces: list[str] = []
    current: list[str] = []
    count = 0
    for line in block.split("\n"):
        words = line.split()
        if len(words) > budget:
            if current:
                pieces.append("\n".join(current))
                current, count = [], 0
            pieces.extend(" ".join(words[i : i + budget]) for i in range(0, len(words), budget))
            continue
        if count + len(words) > budget and current:
            pieces.append("\n".join(current))
            current, count = [], 0
        current.append(line)
        count += len(words)
    if current:
        pieces.append("\n".join(current))
    return pieces


def _pack(blocks: list[str], budget: int) -> list[str]:
    parts: list[str] = []
    current: list[str] = []
    count = 0
    for block in blocks:
        n = len(block.split())
        if n > budget:
            if current:
                parts.append("\n\n".join(current))
                current, count = [], 0
            parts.extend(_split_long(block, budget))
            continue
        if count + n > budget and current:
            parts.append("\n\n".join(current))
            current, count = [], 0
        current.append(block)
        count += n
    if current:
        parts.append("\n\n".join(current))
    return parts


def chunk_markdown(text: str, source: str, project: str, page_url: str, max_words: int = 400) -> list[Chunk]:
    """Split a page at #, ##, ### headings (never inside fenced code), then pack each
    section into parts of at most `max_words` words, each prefixed with its heading."""
    sections: list[tuple[tuple[str, ...], str, list[str]]] = []  # (heading_path, anchor, body lines)
    stack: list[tuple[int, str]] = []
    seen: dict[str, int] = {}
    anchor = ""
    body: list[str] = []
    in_fence = False

    def close() -> None:
        sections.append((tuple(t for _, t in stack), anchor, body))

    for line in text.splitlines():
        if _FENCE.match(line):
            in_fence = not in_fence
        m = None if in_fence else _HEADING.match(line)
        if not m:
            body.append(line)
            continue
        close()
        level = len(m.group(1))
        raw = m.group(2)
        id_match = _EXPLICIT_ID.search(raw)
        title = _EXPLICIT_ID.sub("", raw).strip()
        base_anchor = id_match.group(1) if id_match else slugify(title)
        dup = seen.get(base_anchor, 0)
        seen[base_anchor] = dup + 1
        anchor = base_anchor if dup == 0 else f"{base_anchor}-{dup}"
        while stack and stack[-1][0] >= level:
            stack.pop()
        stack.append((level, title))
        body = []
    close()

    chunks: list[Chunk] = []
    for heading_path, sec_anchor, lines in sections:
        blocks = _blocks(lines)
        if not blocks:
            continue
        header = heading_path[-1] if heading_path else ""
        budget = max(1, max_words - len(header.split()))
        url = f"{page_url}#{sec_anchor}" if sec_anchor else page_url
        for n, part in enumerate(_pack(blocks, budget)):
            chunks.append(
                Chunk(
                    id=f"{project}:{source}#{sec_anchor}:{n}",
                    project=project,
                    source=source,
                    heading_path=heading_path,
                    anchor=sec_anchor,
                    url=url,
                    text=f"{header}\n\n{part}" if header else part,
                )
            )
    return chunks
