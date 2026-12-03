from rag.loaders.markdown import load_markdown


def _load(text: str, **kw):
    return load_markdown(text, project="p", source="docs/x.md", url="https://x/", **kw)


def test_sections_cover_text_and_spans_start_at_heading_lines():
    doc = _load("intro\n# A\nx\n## B\ny\n")
    assert [s.heading_path for s in doc.sections] == [(), ("A",), ("A", "B")]
    assert [s.level for s in doc.sections] == [0, 1, 2]
    b = doc.sections[2]
    assert doc.text[b.start : b.end].startswith("## B")
    assert doc.text[b.body_start : b.end] == "y\n"
    assert doc.sections[0].start == 0
    assert doc.sections[-1].end == len(doc.text)
    for prev, nxt in zip(doc.sections, doc.sections[1:]):
        assert prev.end == nxt.start
    assert doc.title == "A"
    assert doc.report.loader == "markdown"


def test_title_falls_back_to_source_stem_without_headings():
    doc = _load("just text\n")
    assert doc.title == "x"
    assert [(s.level, s.anchor) for s in doc.sections] == [(0, "")]


def test_both_heading_id_forms_are_anchors_and_stripped():
    doc = _load("# T { #t-id }\n## U {#u-id}\n")
    assert [s.anchor for s in doc.sections] == ["t-id", "u-id"]
    assert [s.heading_path for s in doc.sections] == [("T",), ("T", "U")]
    assert "{#" not in doc.text and "{ #" not in doc.text


def test_hash_lines_inside_fences_do_not_split():
    text = (
        "# A\n"
        "```python\n# comment\nx = 1\n```\n"
        "/// note\n\n    ```python\n    # indented comment\n    ```\n\n///\n"
        "## B\nend\n"
    )
    doc = _load(text)
    assert [s.anchor for s in doc.sections] == ["a", "b"]


def test_crlf_and_lf_inputs_give_identical_documents():
    lf = "# A\nx\n\n## B\ny\n"
    assert _load(lf.replace("\n", "\r\n")) == _load(lf)


def test_repeated_headings_get_suffixed_anchors():
    doc = _load("### Fixes\na\n### Fixes\nb\n### Fixes\nc\n")
    assert [s.anchor for s in doc.sections] == ["fixes", "fixes_1", "fixes_2"]


def test_longer_fence_contains_shorter_fence():
    doc = _load("# A\n````md\n```\n# not a heading\n```\n````\ntext\n")
    assert [s.anchor for s in doc.sections] == ["a"]


def test_explicit_id_with_dot():
    doc = _load("## Part {#section-1.2}\nbody\n")
    assert doc.sections[0].anchor == "section-1.2"
    assert doc.sections[0].heading_path == ("Part",)


def test_front_matter_removed_only_when_enabled():
    raw = "---\ndescription: x\n---\n\n# T\nbody\n"
    doc = _load(raw, strip_front_matter=True)
    assert doc.text.startswith("# T")
    assert "front-matter" in doc.report.dropped
    kept = _load(raw)
    assert kept.text.startswith("---\ndescription: x")
    assert kept.report.dropped == ()


def test_unclosed_front_matter_is_kept():
    doc = _load("---\nno end\n# T\n", strip_front_matter=True)
    assert doc.text.startswith("---\nno end")
    assert doc.report.warnings
