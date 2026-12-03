"""HTML loader: main content only, sections at h1-h3, built straight from the DOM.

It does not round-trip through markdown, so page text that looks like markdown
(`# of users`, a line of backticks inside `<pre>`) and unusual heading ids
(`module-os.path`) cannot be misread. The DOM walk is iterative, so deeply nested
markup cannot exhaust the Python stack. No network access: the caller supplies bytes.
"""

from __future__ import annotations

import re
from collections import Counter
from pathlib import PurePosixPath

from bs4 import BeautifulSoup
from bs4.element import Comment, Declaration, Doctype, NavigableString, ProcessingInstruction, Tag

from rag.document import Document, LoadError, LoadReport, Section
from rag.loaders._syntax import AnchorRegistry, slugify

_REMOVE_TAGS = ("script", "style", "noscript", "template", "svg", "nav")
_REMOVE_ROLES = ("navigation", "search")
_SECTION_HEADINGS = {"h1": 1, "h2": 2, "h3": 3}
_MINOR_HEADINGS = ("h4", "h5", "h6")
_PAGE_CHROME = ("header", "footer", "aside")
_SKIP_STRINGS = (Comment, Declaration, Doctype, ProcessingInstruction)
_SPACE = re.compile(r"\s+")
_TOKEN_SPLIT = re.compile(r"[-_\s]+")
# Class or id tokens that mark page furniture (readability-style "unlikely candidates").
# Matched as whole tokens, so `language-python` does not match anything here.
_BOILERPLATE_TOKENS = frozenset(
    "ads advert banner breadcrumb breadcrumbs catlinks cookie editsection headerlink navbox "
    "noprint portlet printfooter promo sidebar skip social toc".split()
)
# Never removed by the class/id heuristic: they hold content even when styled oddly.
_PROTECTED = frozenset(("pre", "code", "table", "main", "article", "body", "html"))
_BLOCK_TAGS = frozenset(
    "address article aside blockquote body dd details dialog div dl dt fieldset figcaption figure footer "
    "form header hgroup hr main p section summary".split()
)
NO_TEXT_WARNING = "no text found in the page's main content"

Item = tuple[str, int, str, str]  # (kind, level, text, id); kind is "heading", "block" or "list"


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

    main, is_fallback = _main_content(soup)
    dropped = _strip_non_content(main, is_fallback)
    text, sections = _assemble(_walk(main))
    warnings = () if text.strip() else (NO_TEXT_WARNING,)
    return Document(
        project=project,
        source=source,
        url=url,
        title=title,
        text=text,
        sections=tuple(sections),
        report=LoadReport(loader="html", dropped=tuple(dropped), warnings=warnings),
    )


def _main_content(soup: BeautifulSoup) -> tuple[Tag, bool]:
    """The main content element, and whether it is the whole-page fallback."""
    main = soup.find("main") or soup.find(attrs={"role": "main"})
    if isinstance(main, Tag):
        return main, False
    articles = [a for a in soup.find_all("article") if isinstance(a, Tag)]
    if articles:
        return max(articles, key=lambda a: len(a.get_text(" ", strip=True))), False
    return (soup.body or soup), True


def _has_section_heading(tag: Tag) -> bool:
    return tag.find(list(_SECTION_HEADINGS)) is not None


def _strip_non_content(main: Tag, is_fallback: bool) -> list[str]:
    counts: Counter[str] = Counter()
    if is_fallback and main.name != "body":
        # No <body> tag: keep <head> and <title> text out of the content.
        for tag in list(main.find_all(["head", "title"])):
            if not tag.decomposed:
                tag.decompose()
    targets = list(main.find_all(_REMOVE_TAGS))
    targets += [t for t in main.find_all(attrs={"role": True}) if t.get("role") in _REMOVE_ROLES]
    for tag in targets:
        if tag.decomposed:
            continue
        counts[tag.name if tag.name in _REMOVE_TAGS else f"role={tag.get('role')}"] += 1
        tag.decompose()

    if is_fallback:
        # Without <main> or <article>, site header, footer and sidebars sit in the content.
        for tag in list(main.find_all(_PAGE_CHROME)):
            if tag.decomposed or tag.find_parent("article") or _has_section_heading(tag):
                continue
            counts[tag.name] += 1
            tag.decompose()

    main_chars = len(main.get_text(" ", strip=True)) or 1
    for tag in list(main.find_all(True)):
        if tag.decomposed:
            continue
        if tag.has_attr("hidden") or tag.get("aria-hidden") == "true":
            counts["hidden"] += 1
            tag.decompose()
        elif (
            tag.name not in _PROTECTED
            and _is_boilerplate(tag)
            and not _has_section_heading(tag)
            and len(tag.get_text(" ", strip=True)) < main_chars / 2
        ):
            counts["boilerplate"] += 1
            tag.decompose()
    return [f"{name}:{n}" for name, n in sorted(counts.items())]


def _is_boilerplate(tag: Tag) -> bool:
    classes = tag.get("class") or []
    words = " ".join([*classes, str(tag.get("id") or "")])
    return any(token in _BOILERPLATE_TOKENS for token in _TOKEN_SPLIT.split(words.lower()) if token)


def _table_rows(table: Tag) -> str:
    rows = []
    for tr in table.find_all("tr"):
        if tr.find_parent("table") is not table:
            continue  # a nested table's rows are already in its cell's text
        cells = [_clean(c.get_text(" ")) for c in tr.find_all(["th", "td"], recursive=False)]
        if any(cells):
            rows.append(" | ".join(cells))
    return "\n".join(rows)


def _walk(main: Tag) -> list[Item]:
    """Items in document order. Inline content accumulates into paragraphs; only block
    boundaries end a paragraph. List items recurse, so code and headings inside them keep
    their structure; the first block of each item gets a `- ` prefix."""
    items: list[Item] = []
    para: list[str] = []
    prefix = ""

    def emit(kind: str, text: str) -> None:
        nonlocal prefix
        if not text.strip():
            return
        items.append((kind, 0, prefix + text, ""))
        prefix = ""

    def flush() -> None:
        joined = _clean("".join(para))
        para.clear()
        if joined:
            emit("block", joined)

    # Work stack: ("node", element) or (marker, payload); children are pushed in reverse.
    stack: list[tuple[str, object]] = [("children", main)]
    while stack:
        kind, obj = stack.pop()
        if kind == "flush":
            flush()
            continue
        if kind == "li_start":
            flush()
            prefix = "- "
            continue
        if kind == "li_end":
            flush()
            prefix = ""
            start = int(obj)  # type: ignore[call-overload]
            # A simple item (one block) joins the list block before it: "- one\n- two".
            if len(items) == start + 1 and items[-1][0] == "block" and start > 0 and items[start - 1][0] == "list":
                prev = items[start - 1]
                items[start - 1] = ("list", 0, prev[2] + "\n" + items.pop()[2], "")
            elif len(items) == start + 1 and items[-1][0] == "block":
                last = items.pop()
                items.append(("list", 0, last[2], ""))
            continue
        if kind == "children":
            stack.extend(("node", child) for child in reversed(list(obj.children)))
            continue

        node = obj
        if isinstance(node, _SKIP_STRINGS):
            continue
        if isinstance(node, NavigableString):
            para.append(str(node))
            continue
        if not isinstance(node, Tag):
            continue
        name = node.name
        if name in _SECTION_HEADINGS:
            flush()
            heading = _clean(node.get_text(" "))
            if heading:
                items.append(("heading", _SECTION_HEADINGS[name], heading, str(node.get("id") or "").strip()))
        elif name in _MINOR_HEADINGS:
            flush()
            emit("block", _clean(node.get_text(" ")))
        elif name == "pre":
            flush()
            emit("block", node.get_text().strip("\n"))
        elif name == "table":
            flush()
            emit("block", _table_rows(node))
        elif name == "br":
            para.append("\n")
        elif name == "li":
            stack.append(("li_end", len(items) + (1 if _clean("".join(para)) else 0)))
            stack.append(("children", node))
            stack.append(("li_start", None))
        elif name in ("ul", "ol") or name in _BLOCK_TAGS:
            flush()
            stack.append(("flush", None))
            stack.append(("children", node))
        else:
            stack.append(("children", node))
    flush()
    return items


def _assemble(items: list[Item]) -> tuple[str, list[Section]]:
    parts: list[str] = []
    sections: list[Section] = []
    offset = 0
    path: tuple[str, ...] = ()
    anchor = ""
    level = 0
    start = 0
    body_start = 0
    stack: list[tuple[int, str]] = []
    anchors = AnchorRegistry()

    def close() -> None:
        if offset > start:
            sections.append(Section(path, anchor, level, start, offset, body_start))

    for kind, item_level, text, element_id in items:
        if kind != "heading":
            piece = text + "\n\n"
            parts.append(piece)
            offset += len(piece)
            continue
        close()
        anchor = anchors.make(element_id or slugify(text))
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
