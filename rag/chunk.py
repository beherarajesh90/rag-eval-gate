"""Heading-aware chunking of a loaded `Document` (any format).

Chunk size is measured with `approx_tokens` (characters / 4), not words: resolved code
is far denser in tokens than prose. Size is tuned by ablation in P1.
"""

from __future__ import annotations

import math
import re
from pathlib import Path

from rag.document import Document
from rag.loaders._syntax import FenceTracker, slugify
from rag.types import Chunk

__all__ = ["approx_tokens", "chunk_document", "resolve_code_includes", "slugify"]

# Include directives seen in the FastAPI docs (paths are relative to docs/en/):
#   {* ../../docs_src/first_steps/tutorial001.py hl[1] *}
#   {* ../../docs_src/dependencies/tutorial013.py ln[19:21] *}   (only those lines)
#   {!> ../../docs_src/generate_clients/tutorial004.js!}
#   {!../../docs_src/templates/templates/item.html!}
_STAR_INCLUDE = re.compile(r"\{\*\s*(\S+)([^}]*?)\*\}")
_BANG_INCLUDE = re.compile(r"\{!>?\s*([^!]+?)\s*!\}")
_LN_SPEC = re.compile(r"ln\[([^\]]*)\]")
_LANG_BY_SUFFIX = {".py": "python", ".js": "javascript", ".ts": "typescript", ".html": "html", ".json": "json"}



def approx_tokens(text: str) -> int:
    return math.ceil(len(text) / 4)


def _select_lines(code: str, spec: str) -> str:
    """Keep 1-based inclusive line ranges like "2:3,5"."""
    lines = code.split("\n")
    keep: list[str] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        start, _, end = part.partition(":")
        lo = int(start)
        hi = int(end) if end else lo
        keep.extend(lines[lo - 1 : hi])
    return "\n".join(keep)


def resolve_code_includes(text: str, repo_root: Path) -> str:
    """Replace include directives in one page with fenced code blocks.

    Paths resolve against `repo_root/docs/en`. A target that is missing or outside
    `repo_root` becomes `[missing code: <path>]`. `ln[...]` keeps only those lines. An
    identical include repeated later in the same page becomes a one-line reference.
    """
    base = repo_root / "docs" / "en"
    root = repo_root.resolve()
    seen: set[tuple[str, str]] = set()

    def inline(rel: str, ln_spec: str, fenced: bool) -> str:
        target = (base / rel).resolve()
        if not target.is_relative_to(root) or not target.is_file():
            return f"[missing code: {rel}]"
        short = target.relative_to(root).as_posix()
        if (short, ln_spec) in seen:
            return f"(same code as above: {short})"
        seen.add((short, ln_spec))
        code = target.read_text(encoding="utf-8").rstrip("\n")
        if ln_spec:
            code = _select_lines(code, ln_spec)
        if not fenced:
            return code
        lang = _LANG_BY_SUFFIX.get(target.suffix, "")
        return f"```{lang}\n{code}\n```"

    def star(m: re.Match[str]) -> str:
        # {* *} stands alone in the docs, so it becomes its own fenced block.
        ln = _LN_SPEC.search(m.group(2))
        return inline(m.group(1), ln.group(1) if ln else "", fenced=True)

    def bang(m: re.Match[str]) -> str:
        # {! !} already sits inside a fence in the docs, so it inlines raw code.
        return inline(m.group(1), "", fenced=False)

    return _BANG_INCLUDE.sub(bang, _STAR_INCLUDE.sub(star, text))


def _blocks(lines: list[str]) -> list[str]:
    """Split body lines into blank-line separated blocks; a fenced code block is never split here."""
    blocks: list[str] = []
    current: list[str] = []
    fences = FenceTracker()
    for line in lines:
        in_fence = fences.feed(line)
        if not in_fence and not line.strip():
            if current:
                blocks.append("\n".join(current))
                current = []
            continue
        current.append(line)
    if current:
        blocks.append("\n".join(current))
    return blocks


def _hard_wrap(line: str, budget: int) -> list[str]:
    """Split one over-budget line at spaces where possible, else by characters."""
    limit = budget * 4
    pieces: list[str] = []
    current = ""
    for word in line.split(" "):
        while len(word) > limit:
            if current:
                pieces.append(current)
                current = ""
            pieces.append(word[:limit])
            word = word[limit:]
        candidate = f"{current} {word}" if current else word
        if len(candidate) > limit:
            pieces.append(current)
            current = word
        else:
            current = candidate
    if current:
        pieces.append(current)
    return pieces


def _pack(units: list[str], budget: int, sep: str) -> list[str]:
    """Greedily join units with `sep` so each part stays within `budget` approx tokens."""
    parts: list[str] = []
    current = ""
    for unit in units:
        candidate = f"{current}{sep}{unit}" if current else unit
        if approx_tokens(candidate) <= budget:
            current = candidate
            continue
        if current:
            parts.append(current)
        if approx_tokens(unit) <= budget:
            current = unit
        elif sep == "\n\n":
            sub = _pack(unit.split("\n"), budget, "\n")
            parts.extend(sub[:-1])
            current = sub[-1]
        else:
            sub = _hard_wrap(unit, budget)
            parts.extend(sub[:-1])
            current = sub[-1]
    if current:
        parts.append(current)
    return parts


def _locate(text: str, part: str, cursor: int, limit: int) -> tuple[int, int]:
    """Span of `part` in `text[cursor:limit]`: find each non-blank line of the part in
    order, every search starting where the previous line ended. Searching only for the
    first and last line would fail on fences (a closing ``` matches inside ```Python).
    Returns (-1, -1) if a line is not found."""
    start = end = -1
    for line in part.split("\n"):
        if not line.strip():
            continue
        found = text.find(line, cursor, limit)
        if found < 0:
            return -1, -1
        if start < 0:
            start = found
        end = cursor = found + len(line)
    return start, end


# Each chunk repeats its heading; a capped prefix keeps a pathological heading from
# shrinking the body budget to nothing (FastAPI's longest heading is 89 characters).
MAX_HEADER_CHARS = 200


def chunk_document(doc: Document, max_tokens: int = 500) -> list[Chunk]:
    """Pack each section body into parts of at most `max_tokens` approx tokens, each
    prefixed with its heading. Works for any loader's `Document`.

    Ids are `{project}:{source}#{anchor}:{n}`; URLs are `{doc.url}#{anchor}`, or
    `doc.url` for content before the first heading.
    """
    chunks: list[Chunk] = []
    for section in doc.sections:
        blocks = _blocks(doc.text[section.body_start : section.end].splitlines())
        if not blocks:
            continue
        header = section.heading_path[-1][:MAX_HEADER_CHARS] if section.heading_path else ""
        budget = max(1, max_tokens - approx_tokens(f"{header}\n\n") if header else max_tokens)
        url = f"{doc.url}#{section.anchor}" if section.anchor else doc.url
        cursor = section.body_start
        for n, part in enumerate(_pack(blocks, budget, "\n\n")):
            if not part.strip():
                continue  # whitespace-only tail of an unclosed fence: nothing to retrieve
            start, end = _locate(doc.text, part, cursor, section.end)
            if start < 0:
                # Not expected (packed lines are substrings of the body); keep the span
                # ordered and inside the unread rest of the section, and do not advance.
                start, end = cursor, section.end
            else:
                cursor = end
            chunks.append(
                Chunk(
                    id=f"{doc.project}:{doc.source}#{section.anchor}:{n}",
                    project=doc.project,
                    source=doc.source,
                    heading_path=section.heading_path,
                    anchor=section.anchor,
                    url=url,
                    text=f"{header}\n\n{part}" if header else part,
                    start=start,
                    end=end,
                )
            )
    return chunks
