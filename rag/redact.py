"""Best-effort removal of personal data and secrets from user text before it is stored.

Used for stored feedback (P5). It replaces emails, phone numbers, long digit runs (card and
account numbers), public IPv4 addresses and key-shaped tokens with placeholders, and keeps
technical text such as status codes, ports, versions, loopback and private addresses, and
identifiers. It is a pattern filter, not a guarantee: names and addresses in prose pass through.
"""

from __future__ import annotations

import ipaddress
import re

_SECRET = re.compile(
    r"\b(?:sk|gsk|pk|rk|ghp|gho|ghs|github_pat|hf|xox[abpr])[-_][A-Za-z0-9_-]{16,}"
    r"|\beyJ[\w-]{5,}\.[\w-]{5,}\.[\w-]{5,}"
)
# Key-shaped: one unbroken run of 32+ letters, digits, "_" or "-" (not a path or URL segment).
_LONG_TOKEN = re.compile(r"(?<![\w/+.-])[A-Za-z0-9_-]{32,}(?![\w/+.-])")
_EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_IPV4 = re.compile(r"(?<![\d.])(\d{1,3}(?:\.\d{1,3}){3})(?![\d.])")
_CARD = re.compile(r"(?<![\d.])\d{4}(?:[ -]?\d{4}){2,3}(?![\d.])")
_DIGITS = re.compile(r"(?<![\d.])\d{9,}(?![\d.])")
_PHONE = re.compile(r"(?<![\w.])(?:\+\d{1,3}[ -]?)?(?:\(\d{2,4}\)[ -]?)?\d{2,5}(?:[ -]\d{2,5}){1,3}(?![\w.])")
_MIN_PHONE_DIGITS = 7
_MIN_TOKEN_DIGITS = 4  # identifiers such as get_swagger_ui_oauth2_redirect_html have fewer
_ISO_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")
# Only the RFC 1918 ranges count as local; Python's is_private also covers documentation ranges.
_LOCAL_NETS = tuple(ipaddress.IPv4Network(n) for n in ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16"))


def _long_token(m: re.Match[str]) -> str:
    s = m.group(0)
    digits = sum(c.isdigit() for c in s)
    letters = sum(c.isalpha() for c in s)
    return "[secret]" if digits >= _MIN_TOKEN_DIGITS and letters >= _MIN_TOKEN_DIGITS else s


def _ip(m: re.Match[str]) -> str:
    try:
        addr = ipaddress.IPv4Address(m.group(1))
    except ValueError:
        return m.group(0)
    return m.group(0) if (addr.is_loopback or addr.is_unspecified or any(addr in n for n in _LOCAL_NETS)) else "[ip]"


def _phone(m: re.Match[str]) -> str:
    s = m.group(0)
    if _ISO_DATE.fullmatch(s):
        return s
    return "[phone]" if sum(c.isdigit() for c in s) >= _MIN_PHONE_DIGITS else s


def redact(text: str) -> str:
    text = _SECRET.sub("[secret]", text)
    text = _LONG_TOKEN.sub(_long_token, text)
    text = _EMAIL.sub("[email]", text)
    text = _IPV4.sub(_ip, text)
    text = _CARD.sub("[number]", text)
    text = _DIGITS.sub("[number]", text)
    return _PHONE.sub(_phone, text)
