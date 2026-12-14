"""FastAPI application lifecycle tests without external services."""

from __future__ import annotations

from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest

from aegis_sql import api
from aegis_sql.config import Settings


def test_app_lifespan_builds_graph_and_closes_memory(monkeypatch):
    settings = Settings(pg_dsn="postgresql://user:pass@localhost/db", llm_api_key="test-key")
    memory = SimpleNamespace(saver=object(), store=object())
    llm = object()
    graph = object()
    closed = False
    captured = {}

    @asynccontextmanager
    async def fake_open_memory(received_settings):
        assert received_settings is settings
        try:
            yield memory
        finally:
            nonlocal closed
            closed = True

    def fake_build_graph(**kwargs):
        captured.update(kwargs)
        return graph

    monkeypatch.setattr(api.app, "open_memory", fake_open_memory)
    monkeypatch.setattr(api.app, "ChatOpenAI", lambda **kwargs: llm)
    monkeypatch.setattr(api.app, "build_graph", fake_build_graph)

    app = api.app.create_app(settings=settings)

    async def run_lifespan():
        async with app.router.lifespan_context(app):
            assert app.state.settings is settings
            assert app.state.memory is memory
            assert app.state.graph is graph
            assert captured == {
                "checkpointer": memory.saver,
                "store": memory.store,
                "llm": llm,
            }
            health = next(route for route in app.routes if getattr(route, "path", None) == "/health")
            assert await health.endpoint() == {"status": "ok"}

    import asyncio

    asyncio.run(run_lifespan())

    assert closed is True
    assert app.state.settings is None
    assert app.state.memory is None
    assert app.state.graph is None


def test_app_startup_requires_llm_api_key(monkeypatch):
    opened = False

    @asynccontextmanager
    async def fake_open_memory(_settings):
        nonlocal opened
        opened = True
        yield SimpleNamespace(saver=object(), store=object())

    monkeypatch.setattr(api.app, "open_memory", fake_open_memory)
    app = api.app.create_app(
        settings=Settings(pg_dsn="postgresql://user:pass@localhost/db", llm_api_key="")
    )

    async def run_lifespan():
        async with app.router.lifespan_context(app):
            pytest.fail("startup should reject a missing LLM_API_KEY")

    import asyncio

    with pytest.raises(RuntimeError, match="LLM_API_KEY"):
        asyncio.run(run_lifespan())

    assert opened is False
