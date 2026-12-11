"""Fetch one public web page for the Ingestion Lab without letting a visitor reach inside (SSRF).

The visitor chooses the address, so every step assumes it is hostile:
- only http and https, on ports 80 and 443, with no user name or password in the URL;
- the host is resolved once per request and refused if any of its addresses is not on the
  public internet; the connection then goes to a checked address, so a second DNS answer
  cannot point it elsewhere (rebinding);
- redirects are followed by hand, at most three, each checked the same way;
- the body is at most 2 MB, uncompressed, and the whole fetch has one 10-second deadline,
  which a server that sends one byte at a time cannot stretch.

The standard library's `http.client` is used on purpose: `urllib.request` and `requests`
follow redirects themselves and honour proxy variables, which would go around these checks.

Accepted gap: the name lookup itself has the operating system's timeout, not ours.
"""

from __future__ import annotations

import http.client
import io
import ipaddress
import socket
import ssl
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Any
from urllib.parse import quote, unquote, urljoin, urlsplit

MAX_URL_CHARS = 2048
MAX_BYTES = 2 * 1024 * 1024
MAX_REDIRECTS = 3
DEADLINE_SECONDS = 10.0
CONNECT_SECONDS = 3.0  # per address, so one that does not answer leaves time for the next
USER_AGENT = "document-fetcher/1.0"

# Unreachable and inside targets get one message, so the answer does not say what a name resolves to.
NOT_ALLOWED = "Could not fetch that address. It must be a public web page."
BAD_URL = "Enter a full http or https web address, without a user name, on the standard port."
TOO_SLOW = "The page took too long to arrive."
FAILED = "Could not fetch that page."

_PORTS = {"http": 80, "https": 443}
_REDIRECTS = {301, 302, 303, 307, 308}
_GLOBAL_V6 = ipaddress.ip_network("2000::/3")
# Ranges `ipaddress` counts as public that must still not be fetched: transition schemes that
# carry an IPv4 address inside them, the old 6to4 relay, and Azure's host endpoint.
_DENIED = tuple(ipaddress.ip_network(n) for n in ("2002::/16", "2001::/32", "192.88.99.0/24", "168.63.129.16/32"))
_CONTENT_TYPES = {"text/html": ".html", "application/xhtml+xml": ".html", "application/pdf": ".pdf",
                  "text/markdown": ".md", "text/x-markdown": ".md", "text/plain": ".md"}
_URL_SUFFIXES = (".html", ".htm", ".pdf", ".md", ".markdown")
_UNTYPED = ("", "application/octet-stream", "binary/octet-stream")


class FetchError(Exception):
    """The page could not be fetched. The message is safe to show to the visitor."""


class TooBig(FetchError):
    pass


@dataclass(frozen=True)
class Fetched:
    data: bytes
    content_type: str
    url: str  # after redirects


@dataclass(frozen=True)
class _Target:
    scheme: str
    host: str
    port: int
    path: str


def is_public(address: str) -> bool:
    """True only for an address on the public internet."""
    try:
        ip: Any = ipaddress.ip_address(address)
    except ValueError:
        return False
    if ip.version == 6:
        if ip.ipv4_mapped is not None:
            ip = ip.ipv4_mapped
        elif ip not in _GLOBAL_V6:
            return False
    if not ip.is_global or ip.is_multicast or ip.is_reserved or ip.is_unspecified or ip.is_loopback or ip.is_link_local:
        return False
    return not any(ip in net for net in _DENIED)


def check_url(url: str) -> None:
    """Refuse, without any lookup, a URL that would never be fetched."""
    _parse(url)


def _parse(url: str) -> _Target:
    if len(url) > MAX_URL_CHARS or any(c <= " " or c in "\\\x7f" for c in url):
        raise FetchError(BAD_URL)
    try:
        parts = urlsplit(url)
        scheme = parts.scheme.lower()
        if scheme not in _PORTS or not parts.hostname or "@" in parts.netloc or "%" in parts.netloc:
            raise FetchError(BAD_URL)
        port = parts.port if parts.port is not None else _PORTS[scheme]
        host = parts.hostname.encode("idna").decode("ascii")
        path = quote(parts.path or "/", safe="/%:@!$&'()*+,;=-._~")
        if parts.query:
            path += "?" + quote(parts.query, safe="/?%:@!$&'()*+,;=-._~")
    except (ValueError, UnicodeError) as e:
        raise FetchError(BAD_URL) from e
    if port not in _PORTS.values():
        raise FetchError(BAD_URL)
    return _Target(scheme, host, port, path)


def _addresses(target: _Target, resolver: Callable[..., Any]) -> list[str]:
    try:
        found = resolver(target.host, target.port, type=socket.SOCK_STREAM)
    except (OSError, UnicodeError) as e:
        raise FetchError(NOT_ALLOWED) from e
    addresses = list(dict.fromkeys(info[4][0] for info in found))
    if not addresses or not all(is_public(a) for a in addresses):
        raise FetchError(NOT_ALLOWED)
    return addresses


class _Reader(io.RawIOBase):
    def __init__(self, sock: Any, left: Callable[[], float]) -> None:
        self._sock, self._left = sock, left

    def readable(self) -> bool:
        return True

    def readinto(self, buffer: Any) -> int:
        self._sock.settimeout(self._left())  # each read gets only what remains of the whole deadline
        return self._sock.recv_into(buffer)


class _Timed:
    """The parts of a socket `http.client` uses, bounded by one deadline. The owner closes the socket."""

    def __init__(self, sock: Any, left: Callable[[], float]) -> None:
        self._sock, self._left = sock, left

    def sendall(self, data: bytes) -> None:
        self._sock.settimeout(self._left())
        self._sock.sendall(data)

    def makefile(self, mode: str = "rb", *args: Any, **kwargs: Any) -> io.BufferedReader:
        return io.BufferedReader(_Reader(self._sock, self._left))

    def close(self) -> None:
        pass


def default_tls() -> ssl.SSLContext:
    return ssl.create_default_context()


def _connect(target: _Target, addresses: list[str], dial: Callable[..., Any], left: Callable[[], float]) -> Any:
    error: OSError | None = None
    for address in addresses:
        try:
            return dial((address, target.port), timeout=min(left(), CONNECT_SECONDS))
        except OSError as e:
            error = e
    raise error if error is not None else OSError("no address")


def _get(target: _Target, resolver: Callable[..., Any], dial: Callable[..., Any], tls: Any,
         left: Callable[[], float], max_bytes: int) -> tuple[int, str, str, bytes]:
    """One request: (status, content type, redirect location, body)."""
    sock = _connect(target, _addresses(target, resolver), dial, left)
    try:
        if target.scheme == "https":
            sock.settimeout(left())
            sock = tls.wrap_socket(sock, server_hostname=target.host)
        connection = http.client.HTTPConnection(target.host, target.port)
        connection.sock = _Timed(sock, left)  # already connected to the checked address: no second lookup
        host = f"[{target.host}]" if ":" in target.host else target.host
        if target.port != _PORTS[target.scheme]:
            host += f":{target.port}"
        connection.putrequest("GET", target.path, skip_host=True, skip_accept_encoding=True)
        for name, value in (("Host", host), ("User-Agent", USER_AGENT), ("Accept-Encoding", "identity"),
                            ("Accept", "text/html, application/pdf, text/markdown, text/plain"),
                            ("Connection", "close")):
            connection.putheader(name, value)
        connection.endheaders()
        reply = connection.getresponse()
        if reply.status in _REDIRECTS:
            return reply.status, "", reply.getheader("Location", ""), b""
        if reply.status != 200:
            raise FetchError(f"The site answered with status {reply.status}.")
        if reply.getheader("Content-Encoding", "identity").strip().lower() != "identity":
            raise FetchError("The site sent a compressed page, which the Lab does not unpack.")
        too_big = TooBig(f"Pages up to {max_bytes // (1024 * 1024)} MB.")
        if reply.length is not None and reply.length > max_bytes:
            raise too_big
        body = bytearray()
        while chunk := reply.read1(65536):
            body += chunk
            if len(body) > max_bytes:
                raise too_big
        if reply.length:  # the connection ended before the declared length
            raise FetchError(FAILED)
        content_type = reply.getheader("Content-Type", "").split(";")[0].strip().lower()
        return reply.status, content_type, "", bytes(body)
    finally:
        sock.close()


def fetch(url: str, *, resolver: Callable[..., Any] | None = None, dial: Callable[..., Any] | None = None,
          tls: Any = None, deadline: float = DEADLINE_SECONDS, max_bytes: int = MAX_BYTES) -> Fetched:
    """Fetch `url`, or raise FetchError (TooBig for an oversized page)."""
    resolver, dial, tls = resolver or socket.getaddrinfo, dial or socket.create_connection, tls or default_tls()
    ends = time.monotonic() + deadline

    def left() -> float:
        remaining = ends - time.monotonic()
        if remaining <= 0:
            raise TimeoutError
        return remaining

    try:
        for _ in range(MAX_REDIRECTS + 1):
            status, content_type, location, body = _get(_parse(url), resolver, dial, tls, left, max_bytes)
            if status not in _REDIRECTS:
                return Fetched(body, content_type, url)
            if not location:
                raise FetchError(FAILED)
            url = urljoin(url, location)
        raise FetchError("The page redirected too many times.")
    except TimeoutError as e:
        raise FetchError(TOO_SLOW) from e
    except (OSError, http.client.HTTPException, ValueError) as e:
        raise FetchError(FAILED) from e


def suffix_for(content_type: str, url: str) -> str | None:
    """The file suffix that picks the loader, or None for a kind the Lab does not read."""
    if content_type in _CONTENT_TYPES:
        return _CONTENT_TYPES[content_type]
    suffix = PurePosixPath(urlsplit(url).path).suffix.lower()
    return suffix if content_type in _UNTYPED and suffix in _URL_SUFFIXES else None


def filename_for(url: str, suffix: str) -> str:
    """A name for the fetched document: the page's last path segment, or the host."""
    parts = urlsplit(url)
    last = PurePosixPath(unquote(parts.path)).name
    if PurePosixPath(last).suffix.lower() in _URL_SUFFIXES:
        last = PurePosixPath(last).stem
    return (last or parts.hostname or "page")[:80] + suffix
