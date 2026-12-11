"""Only a correctly signed, current token from the configured issuer can raise a caller's access.

The tests sign tokens with a key made here and hand the verifier the matching public keys;
nothing is fetched from anywhere.
"""

import base64
import json
import time

import jwt
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa

from backend.auth import AuthError, Verifier

ISSUER, AUDIENCE, CLAIM = "https://tenant.example/", "https://api.example", "https://rag/roles"
KEY = rsa.generate_private_key(public_exponent=65537, key_size=2048)
OTHER = rsa.generate_private_key(public_exponent=65537, key_size=2048)


def jwks(key=KEY, kid="k1"):
    public = json.loads(jwt.algorithms.RSAAlgorithm.to_jwk(key.public_key()))
    return {"keys": [{**public, "kid": kid, "use": "sig", "alg": "RS256"}]}


def token(granted=("staff",), key=KEY, kid="k1", alg="RS256", **claims):
    now = int(time.time())
    body = {"iss": ISSUER, "aud": AUDIENCE, "sub": "user-1", "iat": now, "exp": now + 600, CLAIM: list(granted), **claims}
    return jwt.encode({k: v for k, v in body.items() if v is not None}, key, algorithm=alg, headers={"kid": kid})


def verifier(fetch=None, clock=time.monotonic):
    return Verifier(ISSUER, AUDIENCE, "https://tenant.example/keys", CLAIM, "staff", fetch_keys=fetch or (lambda url: jwks()),
                    clock=clock)


def role(t):
    return verifier().role(f"Bearer {t}")


def test_no_header_is_public():
    assert verifier().role(None) == "public" and verifier().role("") == "public"


def test_the_staff_role_comes_from_the_configured_claim():
    assert role(token()) == "staff"
    assert role(token(granted=())) == "public"
    assert role(token(granted=("intern",))) == "public"
    assert role(token(granted=(), role="staff", roles=["staff"])) == "public"  # other claims do not count
    assert verifier().role("Bearer " + token(**{CLAIM: "staff"})) == "staff"
    assert verifier().role("Bearer " + token(**{CLAIM: "not-staff"})) == "public"  # no substring match


def _hs256_with_public_key():
    pem = KEY.public_key().public_bytes(serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo)
    part = lambda d: base64.urlsafe_b64encode(json.dumps(d).encode()).rstrip(b"=")
    import hashlib
    import hmac

    head = part({"alg": "HS256", "kid": "k1"})
    body = part({"iss": ISSUER, "aud": AUDIENCE, "exp": int(time.time()) + 600, CLAIM: ["staff"]})
    mac = base64.urlsafe_b64encode(hmac.new(pem, head + b"." + body, hashlib.sha256).digest()).rstrip(b"=")
    return b".".join((head, body, mac)).decode()


@pytest.mark.parametrize("bad", [
    token(exp=int(time.time()) - 120),
    token(exp=None),
    token(aud="https://other.example"),
    token(aud=None),
    token(iss="https://evil.example/"),
    token(iss=None),
    token(key=OTHER),
    token(kid="unknown"),
    jwt.encode({"iss": ISSUER, "aud": AUDIENCE, "exp": int(time.time()) + 600, CLAIM: ["staff"]}, None, algorithm="none"),
    _hs256_with_public_key(),
    "not.a.token",
    "",
], ids=["expired", "no-expiry", "audience", "no-audience", "issuer", "no-issuer", "signature", "unknown-key",
        "alg-none", "hs256-public-key", "malformed", "empty"])
def test_a_bad_token_is_refused_not_downgraded(bad):
    with pytest.raises(AuthError) as e:
        role(bad)
    assert e.value.status == 401


def test_a_scheme_other_than_bearer_is_refused():
    with pytest.raises(AuthError):
        verifier().role("Basic dXNlcjpwdw==")


def test_keys_are_cached_and_unknown_key_ids_cannot_force_fetches():
    fetches, now = [], [1000.0]
    v = verifier(fetch=lambda url: fetches.append(url) or jwks(), clock=lambda: now[0])
    for _ in range(3):
        assert v.role("Bearer " + token()) == "staff"
    for n in range(5):
        with pytest.raises(AuthError):
            v.role("Bearer " + token(kid=f"made-up-{n}"))
    assert len(fetches) == 1
    now[0] += 61  # after a minute an unknown id may be a rotated key, so look again, once
    with pytest.raises(AuthError):
        v.role("Bearer " + token(kid="made-up"))
    assert len(fetches) == 2


def test_a_rotated_key_is_picked_up():
    keys, now = [jwks()], [1000.0]
    v = verifier(fetch=lambda url: keys[0], clock=lambda: now[0])
    assert v.role("Bearer " + token()) == "staff"
    keys[0], now[0] = jwks(OTHER, "k2"), now[0] + 61
    assert v.role("Bearer " + token(key=OTHER, kid="k2")) == "staff"


def test_unreachable_keys_are_a_server_problem_not_a_bad_token():
    def down(url):
        raise OSError("no route")

    with pytest.raises(AuthError) as e:
        verifier(fetch=down).role("Bearer " + token())
    assert e.value.status == 503
