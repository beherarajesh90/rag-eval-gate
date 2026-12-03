import pytest

from rag.chunk import chunk_document
from rag.document import LoadError
from rag.loaders.pdf import load_pdf
from pdf_fixtures import make_pdf


def _load(data: bytes):
    return load_pdf(data, project="upload", source="paper.pdf", url="https://x/paper.pdf")


def test_one_section_per_page_with_page_anchors():
    doc = _load(make_pdf([["alpha text"], ["beta text"], ["gamma text"]]))
    assert [s.page for s in doc.sections] == [1, 2, 3]
    assert [s.anchor for s in doc.sections] == ["page=1", "page=2", "page=3"]
    assert [s.heading_path for s in doc.sections] == [("Page 1",), ("Page 2",), ("Page 3",)]
    assert all(s.body_start == s.start for s in doc.sections)
    assert "beta text" in doc.text[doc.sections[1].start : doc.sections[1].end]
    assert doc.sections[-1].end == len(doc.text)
    assert doc.report.loader == "pdf"
    assert doc.title == "paper"


def test_outline_titles_become_heading_paths():
    pdf = make_pdf(
        [["intro"], ["setup"], ["more setup"], ["usage"]],
        outline=[("Guide", 1, 0), ("Install", 2, 1), ("Use", 4, 1)],
    )
    doc = _load(pdf)
    assert [s.heading_path for s in doc.sections] == [
        ("Guide",),
        ("Guide", "Install"),
        ("Guide", "Install"),
        ("Guide", "Use"),
    ]
    assert [s.level for s in doc.sections] == [1, 2, 2, 2]
    # The first outline entry is often "Introduction", so it is not used as the title.
    assert doc.title == "paper"


def test_metadata_title_wins():
    doc = _load(make_pdf([["x"]], title="My Paper"))
    assert doc.title == "My Paper"


def test_repeated_header_and_footer_removed_and_reported():
    pages = [[f"body of page {n}"] for n in range(1, 6)]
    doc = _load(make_pdf(pages, header="ACME Report", footer="Page {n} of {total}"))
    assert "ACME Report" not in doc.text
    assert "of 5" not in doc.text
    assert "body of page 3" in doc.text
    assert any(d.startswith("header:") for d in doc.report.dropped)
    assert any(d.startswith("footer:") for d in doc.report.dropped)


def test_header_kept_when_fewer_than_four_pages():
    doc = _load(make_pdf([["a"], ["b"], ["c"]], header="ACME Report"))
    assert "ACME Report" in doc.text


def test_scanned_pdf_gives_empty_document_with_warning():
    doc = _load(make_pdf([[], []]))
    assert doc.text == ""
    assert doc.sections == ()
    assert any("no text layer" in w for w in doc.report.warnings)
    assert chunk_document(doc) == []


def test_pages_without_text_are_skipped():
    doc = _load(make_pdf([["first"], [], ["third"]]))
    assert [s.page for s in doc.sections] == [1, 3]


def test_corrupt_pdf_raises_load_error():
    with pytest.raises(LoadError):
        _load(b"%PDF-1.4 garbage")


def test_user_password_pdf_raises_load_error():
    with pytest.raises(LoadError, match="password"):
        _load(make_pdf([["secret"]], user_password="pw", owner_password="own"))


def test_owner_password_only_pdf_loads():
    # reportlab encrypts with RC4; AES is covered by the pypdf `crypto` extra.
    doc = _load(make_pdf([["restricted but readable"]], owner_password="own"))
    assert "restricted but readable" in doc.text


def test_pdf_document_chunks():
    doc = _load(make_pdf([["alpha text"], ["beta text"]]))
    chunks = chunk_document(doc)
    assert [c.url for c in chunks] == ["https://x/paper.pdf#page=1", "https://x/paper.pdf#page=2"]
    assert chunks[0].text.startswith("Page 1\n\n")
