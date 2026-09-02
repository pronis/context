"""The local event stream: what the proxy is doing, while it does it.

One process, a handful of subscribers (the cockpit, a terminal with `curl -N`), so this is
an in-memory fanout rather than a broker. Best-effort by design: a subscriber that stops
reading drops events instead of holding the request that produced them. The ledger, not this
stream, is the record — a cockpit that missed an event reads it back from there.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

# One slow subscriber must never stall an egress call, so its queue has a ceiling.
BACKLOG = 256


class EventHub:
    def __init__(self, backlog: int = BACKLOG) -> None:
        self._backlog = backlog
        self._queues: set[asyncio.Queue[dict]] = set()

    @asynccontextmanager
    async def subscribe(self) -> AsyncIterator[asyncio.Queue[dict]]:
        queue: asyncio.Queue[dict] = asyncio.Queue(maxsize=self._backlog)
        self._queues.add(queue)
        try:
            yield queue
        finally:
            self._queues.discard(queue)

    @property
    def subscribers(self) -> int:
        return len(self._queues)

    def publish(self, event: str, data: dict) -> None:
        """Synchronous on purpose: the caller is on the request path and never awaits a
        cockpit."""
        for queue in list(self._queues):
            try:
                queue.put_nowait({"event": event, "data": data})
            except asyncio.QueueFull:
                pass


__all__ = ["BACKLOG", "EventHub"]
