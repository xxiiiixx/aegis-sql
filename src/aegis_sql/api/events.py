"""Bounded, process-local event replay for query SSE streams."""

from __future__ import annotations

import asyncio
from collections import deque
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class QueryEvent:
    """One sequenced event in a query's SSE stream."""

    id: int
    event: str
    data: dict[str, Any]


class QueryEventStream:
    """Publish query events and replay a bounded history to reconnecting clients.

    Event history is process-local. If a client reconnects with an event ID that
    cannot be replayed (including after a service restart), the stream emits a
    fresh query snapshot and then continues with newer events.
    """

    def __init__(self, *, max_events: int = 256) -> None:
        if max_events < 1:
            raise ValueError("max_events must be positive")
        self._events: deque[QueryEvent] = deque(maxlen=max_events)
        self._next_id = 1
        self._closed = False
        self._condition = asyncio.Condition()

    @property
    def closed(self) -> bool:
        """Whether the query has emitted a terminal event."""
        return self._closed

    async def publish(
        self,
        event: str,
        data: dict[str, Any],
        *,
        terminal: bool = False,
    ) -> QueryEvent:
        """Append an event, assign its monotonically increasing ID, and wake readers."""
        async with self._condition:
            item = QueryEvent(id=self._next_id, event=event, data=data)
            self._next_id += 1
            self._events.append(item)
            if terminal:
                self._closed = True
            self._condition.notify_all()
            return item

    async def subscribe(
        self,
        last_event_id: int,
        snapshot_factory: Callable[[], Awaitable[dict[str, Any]]],
    ) -> AsyncIterator[QueryEvent]:
        """Replay events after a cursor, resync stale cursors, then wait for new events."""
        cursor = last_event_id
        while True:
            resync_watermark: int | None = None
            async with self._condition:
                latest = self._next_id - 1
                oldest = self._events[0].id if self._events else self._next_id
                if cursor > latest or cursor < oldest - 1:
                    # Capture a watermark before reading the checkpoint. Events
                    # published during that read remain available after this ID.
                    resync_watermark = latest
                else:
                    pending = [item for item in self._events if item.id > cursor]
                    if not pending:
                        if self._closed:
                            return
                        await self._condition.wait_for(
                            lambda cursor=cursor: self._next_id - 1 > cursor or self._closed
                        )
                        continue
                    close_after_batch = self._closed and pending[-1].id >= latest

            if resync_watermark is not None:
                data = await snapshot_factory()
                yield QueryEvent(
                    id=resync_watermark,
                    event="query.resync",
                    data=data,
                )
                cursor = resync_watermark
                continue

            for item in pending:
                yield item
                cursor = item.id
            if close_after_batch:
                return
