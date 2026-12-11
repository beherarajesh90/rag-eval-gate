"""Who is asking: verify an OpenID Connect access token and read the caller's role.

The role decides which documents may be searched, so the rules are strict. Only RS256, with
the issuer, audience and expiry checked; the keys come from the configured address, never from
anything in the token. No header means a public caller. A header that does not verify is
refused outright rather than treated as public, so a broken setup is noticed. The token, its
subject and any email are never logged.
"""

from __future__ import annotations

import json
import logging
import threading
import time
import urllib.request
from collections.abc import Callable
from typing import Any

import jwt

log = logging.getLogger(__name__)

PUBLIC, STAFF = "public", "staff"
KEY_REFETCH_SECONDS = 60  # at most one key fetch a minute, whatever key ids tokens claim
_FETCH_TIMEOUT = 5
_MAX_KEYS_BYTES = 64 * 1024


class AuthError(Exception):
    """The request carried credentials that cannot be accepted. The message is safe to show."""

    def __init__(self, message: str, status: int = 401) -> None:
        super().__init__(message)
        self.status = status


def _fetch_keys(url: str) -> dict[str, Any]:
    # The address is the operator's configuration, not anything a visitor sends.
    with urllib.request.urlopen(url, timeout=_FETCH_TIMEOUT) as response:
        return json.loads(response.read(_MAX_KEYS_BYTES))


class Verifier:
    def __init__(
        self,
        issuer: str,
        audience: str,
        jwks_url: str,
        role_claim: str,
        staff_role: str,
        *,
        fetch_keys: Callable[[str], dict[str, Any]] = _fetch_keys,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._issuer, self._audience, self._url = issuer, audience, jwks_url
        self._claim, self._staff = role_claim, staff_role
        self._fetch, self._clock = fetch_keys, clock
        self._keys: dict[str, Any] = {}
        self._fetched_at: float | None = None
        self._lock = threading.Lock()

    def _key(self, kid: str) -> Any:
        with self._lock:
            due = self._fetched_at is None or self._clock() - self._fetched_at >= KEY_REFETCH_SECONDS
            if kid not in self._keys and due:
                try:
                    self._keys = {k.key_id: k.key for k in jwt.PyJWKSet.from_dict(self._fetch(self._url)).keys}
                except Exception as e:  # network, HTTP or a malformed key set
                    log.warning("signing keys unavailable (%s)", type(e).__name__)
                    raise AuthError("Sign-in cannot be checked right now.", 503) from None
                self._fetched_at = self._clock()
            key = self._keys.get(kid)
        if key is None:
            raise AuthError("That sign-in is not valid. Sign in again.")
        return key

    def role(self, authorization: str | None) -> str:
        """`public` or `staff` for the value of the Authorization header."""
        if not authorization:
            return PUBLIC
        scheme, _, token = authorization.partition(" ")
        if scheme.lower() != "bearer" or not token:
            raise AuthError("That sign-in is not valid. Sign in again.")
        try:
            kid = jwt.get_unverified_header(token).get("kid", "")
            claims = jwt.decode(token, self._key(str(kid)), algorithms=["RS256"], audience=self._audience,
                                issuer=self._issuer, leeway=30, options={"require": ["exp", "iss", "aud"]})
        except jwt.PyJWTError as e:
            log.info("token refused (%s)", type(e).__name__)
            raise AuthError("That sign-in is not valid. Sign in again.") from None
        roles = claims.get(self._claim)
        if isinstance(roles, str):
            roles = [roles]
        return STAFF if isinstance(roles, list) and self._staff in roles else PUBLIC
