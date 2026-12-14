"""Tests for bounded query-event replay and reconnect behavior."""

from __future__ import annotations

import pytest

from aegis_sql.api.events import QueryEventStream


@pytest.mark.asyncio
async def test_subscribe_replays_only_events_after_last_event_id():
    stream = QueryEventStream()
    await stream.publish("query.started", {"thread_id": "t1"})
    await stream.publish("graph.node.completed", {"node": "selector"})
    await stream.publish("query.completed", {"status": "completed"}, terminal=True)

    events = [event async for event in stream.subscribe(1, lambda: _snapshot())]

    assert [event.id for event in events] == [2, 3]
    assert [event.event for event in events] == [
        "graph.node.completed",
        "query.completed",
    ]


@pytest.mark.asyncio
async def test_subscribe_waits_for_new_events_and_finishes_on_terminal_event():
    stream = QueryEventStream()
    await stream.publish("query.started", {"thread_id": "t1"})
    iterator = stream.subscribe(1, _snapshot)

    pending = __import__("asyncio").create_task(anext(iterator))
    await __import__("asyncio").sleep(0)
    await stream.publish("approval.decision_submitted", {"decision": "approve"})
    event = await pending

    assert event.event == "approval.decision_submitted"
    await stream.publish("query.completed", {"status": "completed"}, terminal=True)
    terminal = await anext(iterator)
    assert terminal.event == "query.completed"
    with pytest.raises(StopAsyncIteration):
        await anext(iterator)


@pytest.mark.asyncio
async def test_stale_cursor_receives_snapshot_before_new_events():
    stream = QueryEventStream(max_events=2)
    await stream.publish("event.one", {})
    await stream.publish("event.two", {})
    await stream.publish("event.three", {})

    iterator = stream.subscribe(0, _snapshot)
    resync = await anext(iterator)
    assert resync.id == 3
    assert resync.event == "query.resync"
    assert resync.data == {"status": "completed"}

    await stream.publish("query.completed", {"status": "completed"}, terminal=True)
    terminal = await anext(iterator)
    assert terminal.id == 4
    assert terminal.event == "query.completed"


@pytest.mark.asyncio
async def test_cursor_from_previous_process_is_resynchronized():
    stream = QueryEventStream()
    await stream.publish("query.snapshot", {"status": "awaiting_approval"})

    iterator = stream.subscribe(42, _snapshot)
    event = await anext(iterator)

    assert event.id == 1
    assert event.event == "query.resync"
    assert event.data == {"status": "completed"}
    await stream.publish("query.rejected", {"status": "rejected"}, terminal=True)
    terminal = await anext(iterator)
    assert terminal.event == "query.rejected"


async def _snapshot():
    return {"status": "completed"}
