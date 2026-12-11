"""Fetching a visitor's link without letting them reach inside the server's network (SSRF).

No test touches the internet: a small server on 127.0.0.1 plays the remote site, the resolver
answers with a public address, and the injected `dial` records that address and connects to
the local server instead.
"""

import socket
import ssl
import threading
import time

import pytest

from backend import url_fetch as uf

PUBLIC, OTHER_PUBLIC = "93.184.216.34", "1.1.1.1"


def resolver(*answers):
    """Each call returns the next list of addresses (the last one repeats) and records the host."""
    calls, queue = [], [list(a) for a in answers] or [[PUBLIC]]

    def resolve(host, port, **kwargs):
        calls.append((host, port))
        ips = queue.pop(0) if len(queue) > 1 else queue[0]
        return [(socket.AF_INET6 if ":" in ip else socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, port)) for ip in ips]

    resolve.calls = calls
    return resolve


class Site:
    """Answers each connection with the next scripted reply; keeps the requests it got."""

    def __init__(self, *replies):
        self.replies, self.requests, self.dialled = list(replies), [], []
        self._server = socket.create_server(("127.0.0.1", 0))
        threading.Thread(target=self._serve, daemon=True).start()

    def _serve(self):
        while True:
            try:
                conn, _ = self._server.accept()
            except OSError:
                return
            with conn:
                data = b""
                while b"\r\n\r\n" not in data:
                    got = conn.recv(4096)
                    if not got:
                        break
                    data += got
                self.requests.append(data.decode("latin-1"))
                reply = self.replies.pop(0) if self.replies else page(b"")
                try:
                    if callable(reply):
                        reply(conn)
                    else:
                        conn.sendall(reply)
                except OSError:
                    pass

    def dial(self, address, timeout=None):
        self.dialled.append(address)
        return socket.create_connection(("127.0.0.1", self._server.getsockname()[1]), timeout)

    def close(self):
        self._server.close()


class FakeTLS:
    def __init__(self):
        self.names = []

    def wrap_socket(self, sock, server_hostname):
        self.names.append(server_hostname)
        return sock


def page(body, content_type="text/html", status="200 OK", extra=(), length=True):
    head = [f"HTTP/1.1 {status}", f"Content-Type: {content_type}", "Connection: close", *extra]
    if length:
        head.append(f"Content-Length: {len(body)}")
    return ("\r\n".join(head) + "\r\n\r\n").encode("latin-1") + body


def moved(location, status="302 Found"):
    return page(b"", status=status, extra=[f"Location: {location}"])


@pytest.fixture
def site():
    made = []

    def make(*replies):
        made.append(Site(*replies))
        return made[-1]

    yield make
    for s in made:
        s.close()


def fetch(url, s, resolve=None, **kw):
    return uf.fetch(url, resolver=resolve or resolver(), dial=s.dial, tls=FakeTLS(), **kw)


@pytest.mark.parametrize("address", [
    "127.0.0.1", "10.0.0.1", "172.16.0.1", "192.168.1.1", "169.254.169.254", "100.64.0.1", "100.100.100.200",
    "0.0.0.0", "224.0.0.1", "239.255.255.250", "240.0.0.1", "255.255.255.255", "192.0.2.1", "198.18.0.1",
    "168.63.129.16", "192.88.99.1",
    "::1", "::", "fe80::1", "fe80::1%eth0", "fc00::1", "fd00:ec2::254", "ff02::1", "ff0e::1", "::ffff:127.0.0.1",
    "::ffff:169.254.169.254", "::ffff:168.63.129.16", "::127.0.0.1", "64:ff9b::7f00:1", "2002:7f00:1::", "2001::1", "2001:db8::1",
    "not-an-address",
])
def test_inside_and_special_addresses_are_not_public(address):
    assert uf.is_public(address) is False


@pytest.mark.parametrize("address", [PUBLIC, OTHER_PUBLIC, "8.8.8.8", "2606:4700:4700::1111", "::ffff:8.8.8.8"])
def test_ordinary_addresses_are_public(address):
    assert uf.is_public(address) is True


@pytest.mark.parametrize("url", [
    "file:///etc/passwd", "ftp://example.invalid/a", "gopher://example.invalid/", "example.invalid/a", "http://",
    "http:///a", "http://example.invalid:8080/", "http://example.invalid:22/", "http://example.invalid:99999/",
    "http://user:pw@example.invalid/", "http://user@example.invalid/", "http://exa mple.invalid/",
    "http://example.invalid/\r\nX: 1", "http://example.invalid\\@127.0.0.1/", "http://[fe80::1%25eth0]/",
    "http://" + "a" * 70 + ".invalid/", "http://example.invalid/" + "a" * 3000,
])
def test_unacceptable_urls_are_refused_before_any_lookup(url, site):
    s, r = site(), resolver()
    with pytest.raises(uf.FetchError):
        fetch(url, s, r)
    assert r.calls == [] and s.dialled == []


@pytest.mark.parametrize("answers", [["127.0.0.1"], [PUBLIC, "10.0.0.5"], ["::1"], []])
def test_a_host_with_any_inside_address_is_never_dialled(answers, site):
    s = site()
    with pytest.raises(uf.FetchError) as e:
        fetch("http://sneaky.invalid/", s, resolver(answers))
    assert s.dialled == [] and "127.0.0.1" not in str(e.value) and "10.0.0.5" not in str(e.value)


def test_a_host_that_does_not_resolve_gets_the_same_message_as_a_blocked_one(site):
    def broken(host, port, **kwargs):
        raise socket.gaierror("no such host")

    messages = []
    for resolve in (broken, resolver(["10.0.0.1"])):
        with pytest.raises(uf.FetchError) as e:
            fetch("http://x.invalid/", site(), resolve)
        messages.append(str(e.value))
    assert messages[0] == messages[1]


@pytest.mark.parametrize("url", ["http://127.1/", "http://2130706433/", "http://0x7f000001/", "http://localhost/",
                                 "http://[::1]/", "http://169.254.169.254/latest/meta-data/"])
def test_disguised_inside_addresses_are_refused_with_the_real_resolver(url, site):
    s = site()
    with pytest.raises(uf.FetchError):
        uf.fetch(url, dial=s.dial, tls=FakeTLS())
    assert s.dialled == []


def test_the_page_is_fetched_from_the_checked_address_with_one_lookup(site):
    s = site(page(b"<h1>Hi</h1>", "text/html; charset=utf-8"))
    r = resolver([PUBLIC], ["127.0.0.1"])  # a second lookup would get the inside address (DNS rebinding)
    got = fetch("http://docs.invalid/a%20b/c?q=1#frag", s, r)
    assert got.data == b"<h1>Hi</h1>" and got.content_type == "text/html"
    assert r.calls == [("docs.invalid", 80)] and s.dialled == [(PUBLIC, 80)]
    request = s.requests[0]
    assert request.startswith("GET /a%20b/c?q=1 HTTP/1.1\r\n") and "Host: docs.invalid\r\n" in request
    assert "Accept-Encoding: identity\r\n" in request and "Cookie" not in request


def test_https_checks_the_certificate_against_the_host_name(site):
    s, tls = site(page(b"ok")), FakeTLS()
    uf.fetch("https://docs.invalid/", resolver=resolver(), dial=s.dial, tls=tls)
    assert tls.names == ["docs.invalid"] and s.dialled == [(PUBLIC, 443)] and "Host: docs.invalid\r\n" in s.requests[0]
    default = uf.default_tls()
    assert default.check_hostname and default.verify_mode == ssl.CERT_REQUIRED


def test_the_next_address_is_tried_when_one_does_not_answer(site):
    s = site(page(b"ok"))
    tried = []

    def dial(address, timeout=None):
        tried.append(address[0])
        if address[0] == PUBLIC:
            raise ConnectionRefusedError
        return s.dial(address, timeout)

    got = uf.fetch("http://docs.invalid/", resolver=resolver([PUBLIC, OTHER_PUBLIC]), dial=dial)
    assert got.data == b"ok" and tried == [PUBLIC, OTHER_PUBLIC]


def test_redirects_are_followed_and_each_target_is_checked(site):
    s = site(moved("/b"), moved("https://other.invalid/c", "308 Permanent Redirect"), page(b"end"))
    r = resolver()
    got = fetch("http://docs.invalid/a", s, r)
    assert got.data == b"end" and got.url == "https://other.invalid/c"
    assert r.calls == [("docs.invalid", 80), ("docs.invalid", 80), ("other.invalid", 443)]
    assert s.requests[1].startswith("GET /b ")


@pytest.mark.parametrize("location", ["http://inside.invalid/", "http://127.0.0.1/", "file:///etc/passwd",
                                      "http://docs.invalid:8080/", "//user@docs.invalid/"])
def test_a_redirect_to_a_refused_target_is_not_followed(location, site):
    s = site(moved(location))
    inside = location.startswith(("http://inside", "http://127"))

    def resolve(host, port, **kwargs):
        ip = "10.0.0.1" if inside and host != "docs.invalid" else PUBLIC
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, port))]

    with pytest.raises(uf.FetchError):
        fetch("http://docs.invalid/", s, resolve)
    assert len(s.dialled) == 1


def test_three_redirects_are_followed_and_a_fourth_is_not(site):
    ok = site(moved("/1"), moved("/2"), moved("/3"), page(b"fine"))
    assert fetch("http://docs.invalid/", ok).data == b"fine"
    too_many = site(moved("/1"), moved("/2"), moved("/3"), moved("/4"), page(b"never"))
    with pytest.raises(uf.FetchError):
        fetch("http://docs.invalid/", too_many)
    assert len(too_many.dialled) == 4


@pytest.mark.parametrize("reply", [page(b"x", status="404 Not Found"), page(b"x", status="500 Oops"),
                                   page(b"", status="302 Found"), b"not http at all\r\n\r\n",
                                   page(b"x", extra=["Content-Encoding: gzip"])])
def test_replies_that_are_not_a_plain_page_are_refused(reply, site):
    with pytest.raises(uf.FetchError):
        fetch("http://docs.invalid/", site(reply))


@pytest.mark.parametrize("length", [True, False])
def test_a_body_over_the_limit_is_refused_declared_or_not(length, site):
    s = site(page(b"a" * 101, length=length))
    with pytest.raises(uf.TooBig):
        fetch("http://docs.invalid/", s, max_bytes=100)
    assert fetch("http://docs.invalid/", site(page(b"a" * 100, length=length)), max_bytes=100).data == b"a" * 100


def test_a_reply_cut_short_is_refused(site):
    s = site(b"HTTP/1.1 200 OK\r\nContent-Type: text/html\r\nContent-Length: 50\r\n\r\nonly this")
    with pytest.raises(uf.FetchError):
        fetch("http://docs.invalid/", s)


@pytest.mark.parametrize("head", [b"", b"HTTP/1.1 200 OK\r\nContent-Type: text/html\r\n\r\n"])
def test_a_server_that_drips_cannot_pass_the_deadline(head, site):
    def drip(conn):
        conn.sendall(head)
        for _ in range(100):  # one byte every 50 ms never trips a per-read timeout
            conn.sendall(b"H")
            time.sleep(0.05)

    began = time.monotonic()
    with pytest.raises(uf.FetchError) as e:
        fetch("http://docs.invalid/", site(drip), deadline=0.5)
    assert time.monotonic() - began < 2 and "too long" in str(e.value)


def test_a_silent_server_cannot_pass_the_deadline(site):
    began = time.monotonic()
    with pytest.raises(uf.FetchError):
        fetch("http://docs.invalid/", site(lambda conn: time.sleep(3)), deadline=0.3)
    assert time.monotonic() - began < 2


@pytest.mark.parametrize(("content_type", "url", "suffix"), [
    ("text/html", "http://a.invalid/x", ".html"),
    ("application/xhtml+xml", "http://a.invalid/x", ".html"),
    ("application/pdf", "http://a.invalid/x", ".pdf"),
    ("text/markdown", "http://a.invalid/x", ".md"),
    ("text/plain", "http://a.invalid/README", ".md"),
    ("application/octet-stream", "http://a.invalid/paper.PDF", ".pdf"),
    ("", "http://a.invalid/page.htm?x=1", ".htm"),
    ("image/png", "http://a.invalid/logo.png", None),
    ("application/json", "http://a.invalid/x", None),
])
def test_the_loader_is_picked_from_the_content_type_then_the_url(content_type, url, suffix):
    assert uf.suffix_for(content_type, url) == suffix


@pytest.mark.parametrize(("url", "name"), [
    ("https://a.invalid/tutorial/cors/", "cors.html"),
    ("https://a.invalid/guide.v2.html?x=1", "guide.v2.html"),
    ("https://a.invalid/", "a.invalid.html"),
    ("https://a.invalid/" + "n" * 200, "n" * 80 + ".html"),
])
def test_the_document_is_named_after_the_page(url, name):
    assert uf.filename_for(url, ".html") == name


def test_a_dead_address_does_not_spend_the_whole_deadline(site):
    s = site(page(b"ok"))
    waits = []

    def dial(address, timeout=None):
        waits.append(timeout)
        if address[0] == PUBLIC:
            raise TimeoutError  # e.g. an IPv6 route the host cannot use
        return s.dial(address, timeout)

    assert uf.fetch("http://docs.invalid/", resolver=resolver([PUBLIC, OTHER_PUBLIC]), dial=dial).data == b"ok"
    assert len(waits) == 2 and all(w <= uf.CONNECT_SECONDS < uf.DEADLINE_SECONDS / 2 for w in waits)
