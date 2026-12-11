"""Is the live demo able to serve? Run on a schedule from `.github/workflows/uptime.yml`.

Usage: python -m deploy.probe <backend url> <site url>

The free backend sleeps when idle, so the first request may take about a minute; this is a
check that it wakes and serves, not a measure of continuous uptime. It asks only /health and
the home page: no question is sent and no model quota is used.
"""

from __future__ import annotations

import json
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable

WAIT_SECONDS = 15
TRIES = 16
CALL_TIMEOUT = 60
# No new try after this long: a cold start plus the model load fits, and a hanging backend is
# reported before the job's own ten-minute limit kills the run without a message.
DEADLINE_SECONDS = 300


def _health(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=CALL_TIMEOUT) as response:
        return json.load(response)


def _page(url: str) -> int:
    try:
        with urllib.request.urlopen(url, timeout=CALL_TIMEOUT) as response:
            return response.status
    except urllib.error.HTTPError as e:
        return e.code


def probe(api: str, site: str, *, health: Callable = _health, page: Callable = _page, tries: int = TRIES,
          sleep: Callable = time.sleep, clock: Callable = time.monotonic) -> tuple[bool, str]:
    began, seen, serving = clock(), "no answer", False
    for attempt in range(tries):
        if attempt:
            sleep(WAIT_SECONDS)
            if clock() - began >= DEADLINE_SECONDS:
                break
        try:
            body = health(f"{api}/health")
        except Exception as e:  # sleeping, deploying or down
            seen = type(e).__name__
            continue
        if body.get("status") == "ok" and body.get("chunks", 0) > 0 and body.get("retrieval") != "bm25":
            serving = True
            break
        seen = body.get("reason") or f"unhealthy: {body}"
    if not serving:
        return False, f"backend not serving after {clock() - began:.0f} s: {seen}"
    status = page(site)
    if status != 200:
        return False, f"site returned {status}"
    return True, f"ok: retrieval {body['retrieval']}, {body['chunks']} chunks, ready after {clock() - began:.0f} s"


def main(argv: list[str] | None = None) -> int:
    api, site = (a.rstrip("/") for a in (argv if argv is not None else sys.argv[1:]))
    ok, message = probe(api, site)
    print(message)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
