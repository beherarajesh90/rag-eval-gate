"""In-memory abuse limits for a single-instance demo.

State resets when the process restarts; provider-side rate limits remain the backstop.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from collections.abc import Callable

SECONDS_PER_DAY = 86400
_MAX_TRACKED_KEYS = 10_000


class SlidingWindowLimiter:
    """Allow at most `max_events` per key within any `window_seconds` window."""

    def __init__(self, max_events: int, window_seconds: float, clock: Callable[[], float] = time.monotonic) -> None:
        self._max = max_events
        self._window = window_seconds
        self._clock = clock
        self._events: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def allow(self, key: str) -> bool:
        now = self._clock()
        with self._lock:
            if len(self._events) > _MAX_TRACKED_KEYS:
                self._prune(now)
            q = self._events.setdefault(key, deque())
            while q and now - q[0] >= self._window:
                q.popleft()
            if len(q) >= self._max:
                return False  # blocked attempts are not recorded
            q.append(now)
            return True

    def _prune(self, now: float) -> None:
        stale = [k for k, q in self._events.items() if not q or now - q[-1] >= self._window]
        for k in stale:
            del self._events[k]


class DailyCap:
    """At most `limit` successful takes per UTC day, across all clients."""

    def __init__(self, limit: int, clock: Callable[[], float] = time.time) -> None:
        self._limit = limit
        self._clock = clock
        self._day = -1
        self._count = 0
        self._lock = threading.Lock()

    def take(self) -> bool:
        day = int(self._clock() // SECONDS_PER_DAY)
        with self._lock:
            if day != self._day:
                self._day, self._count = day, 0
            if self._count >= self._limit:
                return False
            self._count += 1
            return True
