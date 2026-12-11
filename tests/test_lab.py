"""Ingestion Lab API (P1b): upload a document, chunk it, search it. No LLM, nothing stored."""

import logging
import threading
from dataclasses import replace

from fastapi.testclient import TestClient

import backend.lab as lab
from backend import url_fetch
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


def _from_url(client, url="https://docs.invalid/guide/"):
    return client.post("/lab/documents/url", json={"url": url})


def _serve(monkeypatch, data=HTML, content_type="text/html", final="https://docs.invalid/guide/", error=None):
    asked = []

    def fake(url, **kwargs):
        asked.append(url)
        if error:
            raise error
        return url_fetch.Fetched(data, content_type, final)

    monkeypatch.setattr(url_fetch, "fetch", fake)
    return asked


def test_a_link_is_fetched_loaded_and_chunked(monkeypatch):
    asked = _serve(monkeypatch)
    client = _client()
    r = _from_url(client)
    assert r.status_code == 201 and asked == ["https://docs.invalid/guide/"]
    body = r.json()
    assert body["loader"] == "html" and "Alpha beta gamma." in body["text"] and "menu" not in body["text"]
    assert client.post(f"/lab/documents/{body['id']}/chunks", json={}).status_code == 200


def test_fetch_failures_become_plain_answers(monkeypatch):
    for error, status in ((url_fetch.FetchError("No."), 422), (url_fetch.TooBig("Pages up to 2 MB."), 413)):
        _serve(monkeypatch, error=error)
        r = _from_url(_client())
        assert r.status_code == status and r.json()["detail"] == str(error)
    _serve(monkeypatch, content_type="image/png", final="https://docs.invalid/logo.png")
    assert _from_url(_client()).status_code == 415


def test_a_fetched_page_obeys_the_upload_limits(monkeypatch):
    _serve(monkeypatch, data=("word " * (lab.MAX_TEXT_CHARS // 5 + 10)).encode(), content_type="text/plain")
    assert _from_url(_client()).status_code == 413


def test_an_inside_address_is_refused_by_the_real_fetcher():
    for url in ("http://127.0.0.1/", "http://169.254.169.254/latest/meta-data/", "http://localhost/"):
        r = _from_url(_client(), url)
        assert r.status_code == 422 and r.json()["detail"] == url_fetch.NOT_ALLOWED


def test_neither_the_link_nor_its_text_is_logged(monkeypatch, caplog):
    _serve(monkeypatch, final="https://secret-host.invalid/private-path")
    with caplog.at_level(logging.DEBUG, logger="backend"):
        _from_url(_client(), "https://secret-host.invalid/private-path?token=abc")
        _serve(monkeypatch, error=url_fetch.FetchError("No."))
        _from_url(_client(), "https://secret-host.invalid/other")
    assert "lab url" in caplog.text
    for secret in ("secret-host", "private-path", "token=abc", "Alpha beta"):
        assert secret not in caplog.text


def test_links_count_against_the_upload_limit(monkeypatch):
    _serve(monkeypatch)
    client = _client(replace(BASE, lab_uploads_per_minute=2))
    assert _upload(client).status_code == 201 and _from_url(client).status_code == 201
    assert _from_url(client).status_code == 429


def test_links_have_a_daily_cap_across_all_visitors(monkeypatch):
    asked = _serve(monkeypatch)
    client = _client(replace(BASE, lab_urls_per_day=1))
    assert _from_url(client).status_code == 201
    r = _from_url(client)
    assert r.status_code == 429 and len(asked) == 1


def test_only_a_few_links_are_fetched_at_once(monkeypatch):
    inside, release = threading.Semaphore(0), threading.Event()

    def slow(url, **kwargs):
        inside.release()
        release.wait(5)
        return url_fetch.Fetched(HTML, "text/html", url)

    monkeypatch.setattr(url_fetch, "fetch", slow)
    client = _client(replace(BASE, lab_uploads_per_minute=20))
    codes = []
    waiting = [threading.Thread(target=lambda: codes.append(_from_url(client).status_code)) for _ in range(lab.URL_FETCHES_AT_ONCE)]
    for t in waiting:
        t.start()
    for _ in waiting:
        assert inside.acquire(timeout=5)
    assert _from_url(client).status_code == 429
    release.set()
    for t in waiting:
        t.join(5)
    assert codes == [201] * lab.URL_FETCHES_AT_ONCE and _from_url(client).status_code == 201


def test_a_huge_link_request_is_refused_before_it_is_read():
    r = _client().post("/lab/documents/url", content=b'{"url": "' + b"a" * 20_000 + b'"}',
                       headers={"Content-Type": "application/json"})
    assert r.status_code == 413


def test_a_link_that_is_never_fetched_does_not_use_the_daily_cap(monkeypatch):
    inside, release = threading.Semaphore(0), threading.Event()

    def slow(url, **kwargs):
        inside.release()
        release.wait(5)
        return url_fetch.Fetched(HTML, "text/html", url)

    monkeypatch.setattr(url_fetch, "fetch", slow)
    client = _client(replace(BASE, lab_uploads_per_minute=20, lab_urls_per_day=lab.URL_FETCHES_AT_ONCE + 1))
    bad = _from_url(client, "file:///etc/passwd")
    assert bad.status_code == 422 and bad.json()["detail"] == url_fetch.BAD_URL
    waiting = [threading.Thread(target=_from_url, args=(client,)) for _ in range(lab.URL_FETCHES_AT_ONCE)]
    for t in waiting:
        t.start()
    for _ in waiting:
        assert inside.acquire(timeout=5)
    assert _from_url(client).status_code == 429  # busy
    release.set()
    for t in waiting:
        t.join(5)
    assert _from_url(client).status_code == 201  # the one request the cap still holds
