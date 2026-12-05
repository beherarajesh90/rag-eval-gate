"""Thumbs feedback (P5): recent answers kept in memory, and where ratings are stored.

The server gives each finished answer an id and keeps its record here for a short time.
POST /feedback names only that id and a rating, so a client can never write its own text
into storage. Ratings go to a payload-only Qdrant collection (Qdrant Cloud in production),
with the answer id as the point id so a second click replaces the first.
"""

from __future__ import annotations

import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from typing import Any, Protocol

ANSWER_LOG_CAPACITY = 500
ANSWER_LOG_TTL_SECONDS = 30 * 60


class AnswerLog:
    """The last `capacity` answers, each readable for `ttl_seconds`."""

    def __init__(self, capacity: int = ANSWER_LOG_CAPACITY, ttl_seconds: float = ANSWER_LOG_TTL_SECONDS,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self._capacity = capacity
        self._ttl = ttl_seconds
        self._clock = clock
        self._items: OrderedDict[str, tuple[float, dict[str, Any]]] = OrderedDict()
        self._lock = threading.Lock()

    def put(self, answer_id: str, record: dict[str, Any]) -> None:
        with self._lock:
            self._items[answer_id] = (self._clock(), record)
            self._items.move_to_end(answer_id)
            while len(self._items) > self._capacity:
                self._items.popitem(last=False)

    def get(self, answer_id: str) -> dict[str, Any] | None:
        with self._lock:
            item = self._items.get(answer_id)
            if item is None:
                return None
            if self._clock() - item[0] >= self._ttl:
                del self._items[answer_id]
                return None
            return item[1]


class FeedbackStore(Protocol):
    def add(self, record: dict[str, Any]) -> None: ...


class MemoryFeedbackStore:
    """Used when no Qdrant Cloud is configured (local runs and tests); lost on restart."""

    def __init__(self) -> None:
        self.records: dict[str, dict[str, Any]] = {}

    def add(self, record: dict[str, Any]) -> None:
        self.records[record["answer_id"]] = dict(record)


FEEDBACK_COLLECTION = "feedback-v1"


def ensure_collection(client: Any, name: str = FEEDBACK_COLLECTION) -> None:
    """Create the payload-only collection if missing, and index `rating`: Qdrant Cloud
    refuses a filter on an unindexed field (local mode does not check). Idempotent."""
    from qdrant_client import models

    if not client.collection_exists(name):
        client.create_collection(name, vectors_config={})
    if "rating" not in (client.get_collection(name).payload_schema or {}):
        client.create_payload_index(name, "rating", models.PayloadSchemaType.KEYWORD)


class QdrantFeedbackStore:
    """Payload-only points in `feedback-v1`; the client opens on first use (a network call)."""

    COLLECTION = FEEDBACK_COLLECTION

    def __init__(self, open_client: Callable[[], Any]) -> None:
        self._open = open_client
        self._client: Any = None
        self._lock = threading.Lock()

    def _ready(self) -> Any:
        with self._lock:
            if self._client is None:
                client = self._open()
                ensure_collection(client, self.COLLECTION)
                self._client = client
            return self._client

    def add(self, record: dict[str, Any]) -> None:
        from qdrant_client import models

        self._ready().upsert(self.COLLECTION, [models.PointStruct(id=record["answer_id"], vector={}, payload=record)])
