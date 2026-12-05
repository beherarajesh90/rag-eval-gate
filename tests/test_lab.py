"""Ingestion Lab API (P1b): upload a document, chunk it, search it. No LLM, nothing stored."""

import logging
from dataclasses import replace

from fastapi.testclient import TestClient

import backend.lab as lab
from backend.app import create_app
from tests.pdf_fixtures import make_pdf
from tests.test_app import BASE, ORIGIN, FakeIndex, FakeLLM

MD = b"# Guide\n\nIntro text about widgets.\n\n## Install\n\nRun pip install widgets to install them.\n\n## Usage\n\nCall widgets.spin() to spin a widget.\n"
HTML = b"<html><body><nav>menu</nav><main><h1>Doc</h1><p>Alpha beta gamma.</p><h2>Part</h2><p>Delta epsilon.</p></main></body></html>"


def _client(settings=BASE, sessions=None):
    app = create_app(settings, FakeIndex(), FakeLLM(), lab_sessions=sessions or lab.LabSessions())
    return TestClient(app)


def _upload(client, data=MD, name="guide.md"):
    return client.post("/lab/documents", files={"file": (name, data, "application/octet-stream")})


def test_upload_markdown_returns_the_load_report():
    r = _upload(_client())
    assert r.status_code == 201
    body = r.json()
    assert body["loader"] == "markdown" and len(body["id"]) >= 20
    assert [s["heading_path"] for s in body["sections"]][-2:] == [["Guide", "Install"], ["Guide", "Usage"]]
    assert "widgets.spin()" in body["text"] and body["chars"] == len(body["text"])


def test_upload_pdf_and_html():
    c = _client()
    pdf = _upload(c, make_pdf([["Page one text about apples."], ["Page two text about pears."]]), "a.pdf").json()
    assert pdf["loader"] == "pdf" and [s["page"] for s in pdf["sections"]] == [1, 2]
    html = _upload(c, HTML, "page.html").json()
    assert html["loader"] == "html" and "menu" not in html["text"]


def test_unsupported_type_is_415():
    assert _upload(_client(), b"x", "notes.docx").status_code == 415


def test_oversized_upload_is_413():
    assert _upload(_client(), b"a" * (lab.MAX_UPLOAD_BYTES + 1), "big.md").status_code == 413


def test_too_many_pdf_pages_is_413():
    pages = [[f"page {i}"] for i in range(lab.MAX_PDF_PAGES + 1)]
    assert _upload(_client(), make_pdf(pages), "long.pdf").status_code == 413


def test_too_much_text_is_413():
    data = ("word " * (lab.MAX_TEXT_CHARS // 5 + 10)).encode()
    assert len(data) < lab.MAX_UPLOAD_BYTES
    assert _upload(_client(), data, "long.md").status_code == 413


def test_document_without_text_is_422_with_a_plain_reason():
    r = _upload(_client(), make_pdf([[]]), "scan.pdf")
    assert r.status_code == 422 and "no text" in r.json()["detail"].lower()


def test_chunks_and_stats_for_a_strategy():
    c = _client()
    doc = _upload(c).json()["id"]
    r = c.post(f"/lab/documents/{doc}/chunks", json={"strategy": "heading", "size": 64, "overlap": 0})
    assert r.status_code == 200
    body = r.json()
    assert body["stats"]["count"] == len(body["chunks"]) >= 2
    first = body["chunks"][0]
    assert first["n"] == 1 and first["text"] and first["tokens"] > 0 and "heading" in first


def test_bad_chunk_parameters_are_422_with_the_chunkers_message():
    c = _client()
    doc = _upload(c).json()["id"]
    r = c.post(f"/lab/documents/{doc}/chunks", json={"strategy": "fixed", "size": 64, "overlap": 40})
    assert r.status_code == 422 and "more than half" in r.json()["detail"]
    r = c.post(f"/lab/documents/{doc}/chunks", json={"strategy": "heading", "size": 64, "overlap": 8})
    assert r.status_code == 422 and "no overlap" in r.json()["detail"]


def test_search_returns_chunk_numbers_of_that_chunking():
    c = _client()
    doc = _upload(c).json()["id"]
    params = {"strategy": "heading", "size": 64, "overlap": 0}
    chunks = c.post(f"/lab/documents/{doc}/chunks", json=params).json()["chunks"]
    r = c.post(f"/lab/documents/{doc}/search", json={**params, "question": "how do I spin a widget", "k": 3})
    assert r.status_code == 200
    hits = r.json()["hits"]
    assert hits and hits[0]["rank"] == 1 and hits[0]["score"] > 0
    assert "spin" in chunks[hits[0]["n"] - 1]["text"]
    assert r.json()["method"] == "bm25"


def test_unknown_or_expired_session_is_404():
    now = [0.0]
    sessions = lab.LabSessions(ttl_seconds=60, clock=lambda: now[0])
    c = _client(sessions=sessions)
    doc = _upload(c).json()["id"]
    params = {"strategy": "heading", "size": 64, "overlap": 0}
    assert c.post("/lab/documents/nope/chunks", json=params).status_code == 404
    now[0] = 61
    assert c.post(f"/lab/documents/{doc}/chunks", json=params).status_code == 404


def test_oldest_session_is_evicted_when_full():
    sessions = lab.LabSessions(max_sessions=2)
    c = _client(sessions=sessions)
    ids = [_upload(c).json()["id"] for _ in range(3)]
    params = {"strategy": "heading", "size": 64, "overlap": 0}
    codes = [c.post(f"/lab/documents/{i}/chunks", json=params).status_code for i in ids]
    assert codes == [404, 200, 200]


def test_lab_has_its_own_limits_and_leaves_the_chat_quota_alone():
    c = _client(replace(BASE, lab_uploads_per_minute=2, per_ip_per_minute=1, daily_cap=1))
    assert [_upload(c).status_code for _ in range(3)] == [201, 201, 429]
    assert c.post("/query", json={"question": "How?"}).status_code == 200  # chat quota untouched


def test_lab_preflight_allowed_from_the_site():
    r = _client().options("/lab/documents", headers={"Origin": ORIGIN, "Access-Control-Request-Method": "POST"})
    assert r.status_code == 200 and r.headers["access-control-allow-origin"] == ORIGIN


def test_document_text_never_reaches_the_logs(caplog):
    caplog.set_level(logging.DEBUG)
    c = _client()
    doc = _upload(c, MD.replace(b"widgets.spin()", b"SECRET-MARKER-42()"), "secret-name.md").json()["id"]
    params = {"strategy": "heading", "size": 64, "overlap": 0}
    c.post(f"/lab/documents/{doc}/chunks", json=params)
    c.post(f"/lab/documents/{doc}/search", json={**params, "question": "SECRET-MARKER-42", "k": 3})
    assert "SECRET-MARKER-42" not in caplog.text and "secret-name" not in caplog.text
