"""Heading-aware markdown chunking for the FastAPI docs.

Chunk size is measured with `approx_tokens` (characters / 4), not words: resolved code
is far denser in tokens than prose. Size is tuned by ablation in P1.
"""

from __future__ import annotations

import math
import re
from pathlib import Path

from rag.types import Chunk

# Include directives seen in the FastAPI docs (paths are relative to docs/en/):
#   {* ../../docs_src/first_steps/tutorial001.py hl[1] *}
#   {* ../../docs_src/dependencies/tutorial013.py ln[19:21] *}   (only those lines)
#   {!> ../../docs_src/generate_clients/tutorial004.js!}
#   {!../../docs_src/templates/templates/item.html!}
_STAR_INCLUDE = re.compile(r"\{\*\s*(\S+)([^}]*?)\*\}")
_BANG_INCLUDE = re.compile(r"\{!>?\s*([^!]+?)\s*!\}")
_LN_SPEC = re.compile(r"ln\[([^\]]*)\]")
_LANG_BY_SUFFIX = {".py": "python", ".js": "javascript", ".ts": "typescript", ".html": "html", ".json": "json"}

_HEADING = re.compile(r"^(#{1,3})\s+(.*?)\s*$")
_EXPLICIT_ID = re.compile(r"\s*\{\s*#([\w-]+)\s*\}\s*$")
_FENCE = re.compile(r"^\s*(```|~~~)")


def approx_tokens(text: str) -> int:
    return math.ceil(len(text) / 4)


def slugify(heading: str) -> str:
    """Python-Markdown toc style: drop punctuation, lowercase, spaces/hyphen runs to one hyphen."""
    value = re.sub(r"[^\w\s-]", "", heading).strip().lower()
    return re.sub(r"[-\s]+", "-", value)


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


def chunk_markdown(text: str, source: str, project: str, page_url: str, max_tokens: int = 500) -> list[Chunk]:
    """Split a page at #, ##, ### headings (never inside fenced code), then pack each
    section into parts of at most `max_tokens` approx tokens, each prefixed with its heading.

    Anchors use the explicit `{ #id }` when present, else `slugify`; repeats within a page
    get `_1`, `_2` suffixes (Python-Markdown toc style, matching the rendered docs site).
    """
    sections: list[tuple[tuple[str, ...], str, list[str]]] = []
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
        anchor = base_anchor if dup == 0 else f"{base_anchor}_{dup}"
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
        budget = max(1, max_tokens - approx_tokens(f"{header}\n\n") if header else max_tokens)
        url = f"{page_url}#{sec_anchor}" if sec_anchor else page_url
        for n, part in enumerate(_pack(blocks, budget, "\n\n")):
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
