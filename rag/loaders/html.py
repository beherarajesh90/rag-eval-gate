"""HTML loader: main content only, sections at h1-h3, built straight from the DOM.

It does not round-trip through markdown, so page text that looks like markdown
(`# of users`, a line of backticks inside `<pre>`) and unusual heading ids
(`module-os.path`) cannot be misread. No network access: the caller supplies bytes.
"""

from __future__ import annotations

import re
from collections import Counter
from pathlib import PurePosixPath

from bs4 import BeautifulSoup
from bs4.element import Comment, Declaration, Doctype, NavigableString, ProcessingInstruction, Tag

from rag.document import Document, LoadError, LoadReport, Section
from rag.loaders._syntax import slugify

_REMOVE_TAGS = ("script", "style", "noscript", "template", "svg", "nav")
_REMOVE_ROLES = ("navigation", "search")
_SECTION_HEADINGS = {"h1": 1, "h2": 2, "h3": 3}
_MINOR_HEADINGS = ("h4", "h5", "h6")
_SKIP_STRINGS = (Comment, Declaration, Doctype, ProcessingInstruction)
_SPACE = re.compile(r"\s+")
_TOKEN_SPLIT = re.compile(r"[-_\s]+")
# Class or id tokens that mark page furniture (readability-style "unlikely candidates").
# Matched as whole tokens, so `language-python` does not match `lang`.
_BOILERPLATE_TOKENS = frozenset(
    "ads advert banner breadcrumb breadcrumbs catlinks cookie editsection headerlink lang navbox "
    "noprint portlet printfooter promo share sidebar skip social toc".split()
)


def _clean(text: str) -> str:
    return _SPACE.sub(" ", text).strip()


def load_html(data: bytes, *, project: str, source: str, url: str) -> Document:
    try:
        soup = BeautifulSoup(data, "html.parser")
    except Exception as e:  # html.parser is lenient; this is a backstop
        raise LoadError(f"Could not read this HTML ({type(e).__name__}).") from e

    title = _clean(soup.title.get_text()) if soup.title else ""
    if not title:
        first_h1 = soup.find("h1")
        title = _clean(first_h1.get_text(" ")) if first_h1 else ""
    title = title or PurePosixPath(source).stem

    main = _main_content(soup)
    dropped = _strip_non_content(main)

    items: list[tuple[str, int, str, str]] = []  # (kind, level, text, id)
    para: list[str] = []
    _walk(main, items, para)
    _flush(items, para)

    text, sections = _assemble(items)
    return Document(
        project=project,
        source=source,
        url=url,
        title=title,
        text=text,
        sections=tuple(sections),
        report=LoadReport(loader="html", dropped=tuple(dropped)),
    )


def _main_content(soup: BeautifulSoup) -> Tag:
    main = soup.find("main") or soup.find(attrs={"role": "main"})
    if isinstance(main, Tag):
        return main
    articles = [a for a in soup.find_all("article") if isinstance(a, Tag)]
    if articles:
        return max(articles, key=lambda a: len(a.get_text(" ", strip=True)))
    return soup.body or soup


def _strip_non_content(main: Tag) -> list[str]:
    counts: Counter[str] = Counter()
    targets = list(main.find_all(_REMOVE_TAGS))
    targets += [t for t in main.find_all(attrs={"role": True}) if t.get("role") in _REMOVE_ROLES]
    for tag in targets:
        if tag.decomposed:
            continue
        counts[tag.name if tag.name in _REMOVE_TAGS else f"role={tag.get('role')}"] += 1
        tag.decompose()
    for tag in list(main.find_all(True)):
        if tag.decomposed:
            continue
        if tag.has_attr("hidden") or tag.get("aria-hidden") == "true":
            counts["hidden"] += 1
            tag.decompose()
        elif _is_boilerplate(tag) and not tag.find(list(_SECTION_HEADINGS)):
            counts["boilerplate"] += 1
            tag.decompose()
    return [f"{name}:{n}" for name, n in sorted(counts.items())]


def _is_boilerplate(tag: Tag) -> bool:
    classes = tag.get("class") or []
    words = " ".join([*classes, str(tag.get("id") or "")])
    return any(token in _BOILERPLATE_TOKENS for token in _TOKEN_SPLIT.split(words.lower()) if token)


def _flush(items: list[tuple[str, int, str, str]], para: list[str]) -> None:
    joined = _clean("".join(para))
    if joined:
        items.append(("block", 0, joined, ""))
    para.clear()


def _walk(node: Tag, items: list[tuple[str, int, str, str]], para: list[str]) -> None:
    """Append ("heading", level, text, id) and ("block", 0, text, "") items in document order.

    Inline content accumulates in `para`; only block boundaries flush it.
    """

    def flush() -> None:
        _flush(items, para)

    for child in node.children:
        if isinstance(child, _SKIP_STRINGS):
            continue
        if isinstance(child, NavigableString):
            para.append(str(child))
            continue
        if not isinstance(child, Tag):
            continue
        name = child.name
        if name in _SECTION_HEADINGS:
            flush()
            heading = _clean(child.get_text(" "))
            if heading:
                items.append(("heading", _SECTION_HEADINGS[name], heading, str(child.get("id") or "").strip()))
        elif name in _MINOR_HEADINGS:
            flush()
            _add_block(items, _clean(child.get_text(" ")))
        elif name == "pre":
            flush()
            _add_block(items, child.get_text().strip("\n"))
        elif name in ("ul", "ol"):
            flush()
            lines = [f"- {_clean(li.get_text(' '))}" for li in child.find_all("li", recursive=False)]
            _add_block(items, "\n".join(line for line in lines if line != "- "))
        elif name == "table":
            flush()
            rows = []
            for tr in child.find_all("tr"):
                cells = [_clean(c.get_text(" ")) for c in tr.find_all(["th", "td"], recursive=False)]
                if any(cells):
                    rows.append(" | ".join(cells))
            _add_block(items, "\n".join(rows))
        elif name == "br":
            para.append("\n")
        elif _is_block(child):
            flush()
            _walk(child, items, para)
            flush()
        else:
            _walk(child, items, para)


_BLOCK_TAGS = frozenset(
    "address article aside blockquote body dd details dialog div dl dt fieldset figcaption figure footer "
    "form header hgroup hr li main p section summary".split()
)


def _is_block(tag: Tag) -> bool:
    return tag.name in _BLOCK_TAGS


def _add_block(items: list[tuple[str, int, str, str]], text: str) -> None:
    if text.strip():
        items.append(("block", 0, text, ""))


def _assemble(items: list[tuple[str, int, str, str]]) -> tuple[str, list[Section]]:
    parts: list[str] = []
    sections: list[Section] = []
    offset = 0
    path: tuple[str, ...] = ()
    anchor = ""
    level = 0
    start = 0
    body_start = 0
    stack: list[tuple[int, str]] = []
    seen: dict[str, int] = {}

    def close() -> None:
        if offset > start:
            sections.append(Section(path, anchor, level, start, offset, body_start))

    for kind, item_level, text, element_id in items:
        if kind == "block":
            piece = text + "\n\n"
            parts.append(piece)
            offset += len(piece)
            continue
        close()
        base = element_id or slugify(text)
        dup = seen.get(base, 0)
        seen[base] = dup + 1
        anchor = base if dup == 0 else f"{base}_{dup}"
        while stack and stack[-1][0] >= item_level:
            stack.pop()
        stack.append((item_level, text))
        path = tuple(t for _, t in stack)
        level = item_level
        start = offset
        line = text + "\n"
        parts.append(line)
        offset += len(line)
        body_start = offset
    close()
    return "".join(parts), sections
