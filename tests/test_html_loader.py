from rag.chunk import chunk_document
from rag.loaders.html import load_html


def _load(html: str | bytes):
    data = html.encode("utf-8") if isinstance(html, str) else html
    return load_html(data, project="upload", source="page.html", url="https://site/page")


def _page(body: str, head: str = "<title>Site Title</title>") -> str:
    return f"<!doctype html><html><head>{head}</head><body>{body}</body></html>"


def test_main_content_only():
    doc = _load(
        _page(
            "<header>Site banner</header><nav>Home | About</nav>"
            "<main><h1>Guide</h1><p>Real content.</p><script>var x = 'js text';</script>"
            "<nav>in-page menu</nav></main>"
            "<aside>Sidebar ads</aside><footer>Copyright</footer>"
        )
    )
    assert "Real content." in doc.text
    for junk in ("Site banner", "Home | About", "js text", "in-page menu", "Sidebar ads", "Copyright"):
        assert junk not in doc.text
    assert doc.report.loader == "html"
    assert "nav:1" in doc.report.dropped and "script:1" in doc.report.dropped


def test_falls_back_to_largest_article_then_body():
    doc = _load(_page("<article><p>short</p></article><article><h2>Big</h2><p>much longer text here</p></article>"))
    assert "much longer text here" in doc.text and "short" not in doc.text
    body_doc = _load(_page("<div><h2>Plain</h2><p>body text</p></div>"))
    assert "body text" in body_doc.text


def test_heading_ids_become_anchors():
    doc = _load(_page("<main><h2 id='install'>Install</h2><p>a</p><h2>Run It</h2><p>b</p></main>"))
    sections = [s for s in doc.sections if s.level > 0]
    assert [s.anchor for s in sections] == ["install", "run-it"]
    assert doc.text[sections[0].start : sections[0].end].startswith("Install\n")
    assert doc.text[sections[0].body_start : sections[0].end].strip() == "a"


def test_repeated_headings_without_ids_get_suffixes():
    doc = _load(_page("<main><h3>Notes</h3><p>a</p><h3>Notes</h3><p>b</p></main>"))
    assert [s.anchor for s in doc.sections if s.level] == ["notes", "notes_1"]


def test_heading_id_with_dot_is_used_verbatim():
    doc = _load(_page("<main><h2 id='module-os.path'>os.path</h2><p>x</p></main>"))
    assert [s.anchor for s in doc.sections if s.level] == ["module-os.path"]


def test_pre_block_with_hash_lines_stays_one_section():
    doc = _load(_page("<main><h2>Code</h2><pre># comment\nx = 1\n# another</pre><p>after</p></main>"))
    assert [s.anchor for s in doc.sections if s.level] == ["code"]
    assert "# comment\nx = 1\n# another" in doc.text


def test_pre_with_backtick_fence_line_keeps_following_headings():
    doc = _load(_page("<main><h2>A</h2><pre>```\ncode\n</pre><h2>B</h2><p>b text</p></main>"))
    assert [s.anchor for s in doc.sections if s.level] == ["a", "b"]


def test_hash_leading_paragraph_is_not_a_heading():
    doc = _load(_page("<main><h2>Stats</h2><p># of users grew</p></main>"))
    assert [s.anchor for s in doc.sections if s.level] == ["stats"]
    assert "# of users grew" in doc.text


def test_lists_and_tables_become_text_lines():
    doc = _load(
        _page("<main><ul><li>one</li><li>two</li></ul><table><tr><th>k</th><th>v</th></tr><tr><td>a</td><td>1</td></tr></table></main>")
    )
    assert "- one\n- two" in doc.text
    assert "k | v\na | 1" in doc.text


def test_h4_to_h6_stay_in_body():
    doc = _load(_page("<main><h2>Top</h2><h4>Detail</h4><p>x</p></main>"))
    assert [s.anchor for s in doc.sections if s.level] == ["top"]
    assert "Detail" in doc.text


def test_declared_charset_is_honored():
    html = b'<html><head><meta charset="windows-1252"><title>t</title></head><body><p>\x93quoted\x94</p></body></html>'
    doc = _load(html)
    assert "“quoted”" in doc.text


def test_no_headings_gives_single_section_titled_by_title_tag():
    doc = _load(_page("<p>just a paragraph</p>"))
    assert doc.title == "Site Title"
    assert len(doc.sections) == 1 and doc.sections[0].level == 0


def test_title_falls_back_to_h1_then_stem():
    assert _load(_page("<h1>Heading One</h1><p>x</p>", head="")).title == "Heading One"
    assert _load(_page("<p>x</p>", head="")).title == "page"


def test_article_header_title_survives():
    doc = _load(_page("<article><header><h1>Post Title</h1></header><p>post body</p></article>"))
    assert "Post Title" in doc.text
    assert [s.heading_path for s in doc.sections if s.level] == [("Post Title",)]


def test_page_wrapped_in_form_keeps_text():
    doc = _load(_page("<form id='aspnetForm'><h2>Inside</h2><p>form-wrapped text</p></form>"))
    assert "form-wrapped text" in doc.text


def test_sections_are_contiguous_and_chunkable():
    doc = _load(_page("<main><p>intro</p><h2>A</h2><p>a</p><h2>B</h2><p>b</p></main>"))
    assert doc.sections[0].start == 0 and doc.sections[-1].end == len(doc.text)
    for prev, nxt in zip(doc.sections, doc.sections[1:]):
        assert prev.end == nxt.start
    chunks = chunk_document(doc)
    assert [c.url for c in chunks] == ["https://site/page", "https://site/page#a", "https://site/page#b"]


def test_inline_elements_do_not_split_paragraphs():
    doc = _load(_page("<main><p>protocol (<code>http</code>, <code>https</code>) and <em>port</em>.</p></main>"))
    assert "protocol (http, https) and port." in doc.text
    assert doc.text.count("\n\n") == 1


def test_headerlink_symbols_removed_from_headings():
    doc = _load(_page("<main><h2 id='origin'>Origin<a class='headerlink' href='#origin'>¶</a></h2><p>x</p></main>"))
    assert [s.heading_path for s in doc.sections if s.level] == [("Origin",)]
    assert "¶" not in doc.text


def test_boilerplate_classes_and_hidden_elements_removed():
    doc = _load(
        _page(
            "<main><div class='vector-dropdown mw-portlet-lang'>25 languages</div>"
            "<h2>History<span class='mw-editsection'>[edit]</span></h2><p>real text</p>"
            "<div aria-hidden='true'>decorative</div><div hidden>secret</div>"
            "<pre class='language-python'>print(1)</pre>"
            "<div class='printfooter'>Retrieved from somewhere</div></main>"
        )
    )
    for junk in ("25 languages", "[edit]", "decorative", "secret", "Retrieved from"):
        assert junk not in doc.text
    assert "real text" in doc.text and "print(1)" in doc.text
    assert [s.heading_path for s in doc.sections if s.level] == [("History",)]


def test_boilerplate_token_on_wrapper_with_headings_is_kept():
    doc = _load(_page("<main><div class='sidebar-layout'><h2>Kept</h2><p>content</p></div></main>"))
    assert "content" in doc.text
