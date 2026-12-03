"""Regression tests from the P1a final review: inputs a public upload could contain."""

import time

from rag.chunk import approx_tokens, chunk_document
from rag.loaders.html import load_html
from rag.loaders.markdown import load_markdown
from rag.loaders.registry import load_bytes


def _md(text: str, **kw):
    return load_markdown(text, project="upload", source="a.md", url="https://x/a", **kw)


def _html(body: str, head: str = "<title>T</title>"):
    data = f"<html><head>{head}</head><body>{body}</body></html>".encode()
    return load_html(data, project="upload", source="p.html", url="https://x/p")


# 1. Deep nesting must not raise RecursionError.
def test_deeply_nested_html_loads():
    doc = _html("<div>" * 3000 + "<p>deep text</p>" + "</div>" * 3000)
    assert "deep text" in doc.text


# 2. Heading regexes must be linear on long whitespace runs.
def test_long_whitespace_heading_line_is_fast():
    start = time.perf_counter()
    doc = _md("# a" + " " * 40000 + "b\nbody\n")
    assert time.perf_counter() - start < 1.0
    assert doc.sections[0].heading_path == ("a" + " " * 40000 + "b",)


# 3. A very long heading must not multiply the output.
def test_long_heading_does_not_explode_chunks():
    doc = _md("# " + "x" * 2100 + "\n" + "word " * 20000)
    chunks = chunk_document(doc)
    assert len(chunks) < 300
    assert all(approx_tokens(c.text) <= 500 for c in chunks)


# 4. Boilerplate heuristics must not delete real content.
def test_code_with_lang_class_is_kept():
    doc = _html('<main><pre class="prettyprint lang-py">print(1)</pre><p>x</p></main>')
    assert "print(1)" in doc.text


def test_wrapper_holding_most_text_is_kept():
    doc = _html('<div class="content no-sidebar"><p>All the article text is here.</p></div>')
    assert "All the article text is here." in doc.text


def test_empty_html_text_warns():
    doc = _html("<script>only()</script>")
    assert doc.text == ""
    assert doc.report.warnings


# 5. Chunk ids and anchors stay unique.
def test_empty_slug_heading_gets_unique_anchor():
    doc = load_bytes(b"intro\n# ***\nbody\n", "a.md")
    chunks = chunk_document(doc)
    assert len({c.id for c in chunks}) == len(chunks) == 2
    assert chunks[1].anchor != ""


def test_explicit_id_colliding_with_suffix_is_deduplicated():
    doc = _md("## Notes\na\n## Notes\nb\n## Other {#notes_1}\nc\n")
    anchors = [s.anchor for s in doc.sections]
    assert len(set(anchors)) == len(anchors) == 3


def test_html_ids_colliding_with_suffix_are_deduplicated():
    doc = _html("<main><h2>Notes</h2><p>a</p><h2>Notes</h2><p>b</p><h2 id='notes_1'>Other</h2><p>c</p></main>")
    anchors = [s.anchor for s in doc.sections if s.level]
    assert len(set(anchors)) == len(anchors) == 3


# 6. List items and tables keep structure.
def test_code_inside_list_item_keeps_line_breaks():
    doc = _html("<main><ol><li><p>Install</p><pre>pip install a\npip install b</pre></li></ol></main>")
    assert "pip install a\npip install b" in doc.text
    assert "- Install" in doc.text


def test_heading_inside_list_item_starts_section():
    doc = _html("<main><ul><li><h2>Step</h2><p>do it</p></li></ul></main>")
    assert [s.anchor for s in doc.sections if s.level] == ["step"]


def test_nested_table_rows_are_not_duplicated():
    doc = _html("<main><table><tr><td>outer<table><tr><td>inner</td></tr></table></td></tr></table></main>")
    assert doc.text.count("inner") == 1


# 7. Front matter must look like YAML.
def test_markdown_rule_lines_are_not_front_matter():
    doc = load_bytes(b"---\n# Title\nintro\n\n---\n## Next\nx\n", "a.md")
    assert "intro" in doc.text
    assert "front-matter" not in doc.report.dropped


# 8. Page chrome is dropped when there is no <main>.
def test_body_fallback_drops_page_chrome():
    doc = _html("<header>Site banner</header><div><p>content</p></div><aside>Sidebar ads</aside><footer>Copyright</footer>")
    assert "content" in doc.text
    for junk in ("Site banner", "Sidebar ads", "Copyright"):
        assert junk not in doc.text


# 9. A UTF-8 byte order mark must not hide the first heading.
def test_markdown_with_bom_keeps_heading():
    doc = load_bytes("﻿# Title\nbody\n".encode("utf-8"), "a.md")
    assert doc.sections[0].heading_path == ("Title",)


def test_html_without_body_tag_keeps_title_out_of_text():
    doc = load_html(b"<title>Tab Title</title><p>content</p>", project="upload", source="p.html", url="")
    assert "Tab Title" not in doc.text and "content" in doc.text


def test_heading_full_of_brace_hash_pairs_is_fast():
    start = time.perf_counter()
    doc = _md("# x " + "{#" * 20000 + "\nbody\n")
    assert time.perf_counter() - start < 1.0
    assert doc.sections[0].level == 1
