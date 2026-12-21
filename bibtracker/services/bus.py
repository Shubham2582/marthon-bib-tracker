"""In-process pub/sub bridging worker threads to asyncio WebSocket clients.

Each subscriber has a bounded queue; a slow client loses its oldest messages
instead of exhausting server memory or blocking the publishers.
"""

from __future__ import annotations

import asyncio
import itertools
import json
import logging
import threading
import time
from typing import Any

log = logging.getLogger(__name__)


class EventBus:
    def __init__(self, maxsize: int = 500) -> None:
        self._subs: dict[int, tuple[asyncio.AbstractEventLoop, asyncio.Queue, set[str] | None]] = {}
        self._ids = itertools.count(1)
        self._lock = threading.Lock()
        self.maxsize = maxsize

    def subscribe(self, topics: set[str] | None = None) -> tuple[int, asyncio.Queue]:
        loop = asyncio.get_running_loop()
        q: asyncio.Queue = asyncio.Queue(maxsize=self.maxsize)
        sid = next(self._ids)
        with self._lock:
            self._subs[sid] = (loop, q, topics)
        return sid, q

    def unsubscribe(self, sid: int) -> None:
        with self._lock:
            self._subs.pop(sid, None)

    @staticmethod
    def _put(q: asyncio.Queue, msg: str) -> None:
        if q.full():
            try:
                q.get_nowait()
            except asyncio.QueueEmpty:  # pragma: no cover
                pass
        q.put_nowait(msg)

    def publish(self, topic: str, data: dict[str, Any]) -> None:
        msg = json.dumps({"topic": topic, "ts": time.time(), "data": data}, default=str)
        with self._lock:
            subs = list(self._subs.items())
        for sid, (loop, q, topics) in subs:
            if topics and not any(topic.startswith(t) for t in topics):
                continue
            try:
                loop.call_soon_threadsafe(self._put, q, msg)
            except RuntimeError:  # loop closed: drop subscriber
                self.unsubscribe(sid)


bus = EventBus()
