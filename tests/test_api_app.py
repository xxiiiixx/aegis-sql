"""FastAPI application lifecycle tests without external services."""

from __future__ import annotations

from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest

import aegis_sql.api.app as api_app
from aegis_sql.config import Settings


async def test_app_lifespan_builds_graph_and_closes_memory(monkeypatch):
    settings = Settings(pg_dsn="postgresql://user:pass@localhost/db", llm_api_key="test-key")
    memory = SimpleNamespace(saver=object(), store=object())
    llm = object()
    graph = object()
    closed = []
    captured = {}

    @asynccontextmanager
    async def fake_open_memory(received_settings):
        assert received_settings is settings
        try:
            yield memory
        finally:
            closed.append(True)

    def fake_build_graph(**kwargs):
        captured.update(kwargs)
        return graph

    monkeypatch.setattr(api_app, "open_memory", fake_open_memory)
    monkeypatch.setattr(api_app, "ChatOpenAI", lambda **kwargs: llm)
    monkeypatch.setattr(api_app, "build_graph", fake_build_graph)

    app = api_app.create_app(settings=settings)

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

    assert closed == [True]
    assert app.state.settings is None
    assert app.state.memory is None
    assert app.state.graph is None


async def test_app_startup_requires_llm_api_key(monkeypatch):
    opened = []

    @asynccontextmanager
    async def fake_open_memory(_settings):
        opened.append(True)
        yield SimpleNamespace(saver=object(), store=object())

    monkeypatch.setattr(api_app, "open_memory", fake_open_memory)
    app = api_app.create_app(
        settings=Settings(pg_dsn="postgresql://user:pass@localhost/db", llm_api_key="")
    )

    with pytest.raises(RuntimeError, match="LLM_API_KEY"):
        async with app.router.lifespan_context(app):
            pytest.fail("startup should reject a missing LLM_API_KEY")

    assert opened == []
