"""FastAPI application factory and process-wide resource lifecycle."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from langchain_openai import ChatOpenAI

from aegis_sql.config import Settings, get_settings
from aegis_sql.graph.builder import build_graph
from aegis_sql.memory import open_memory


def _build_llm(settings: Settings) -> ChatOpenAI:
    """Build the shared chat model and fail fast when its API key is missing."""
    api_key = settings.llm_api_key.strip()
    if not api_key:
        raise RuntimeError("LLM_API_KEY must be configured before starting the AegisSQL API.")

    return ChatOpenAI(
        model=settings.llm_model,
        base_url=settings.llm_base_url,
        api_key=api_key,
        temperature=0,
        timeout=90,
    )


def create_app(*, settings: Settings | None = None) -> FastAPI:
    """Create the API app; expensive resources are opened only in the lifespan."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        runtime_settings = settings or get_settings()
        llm = _build_llm(runtime_settings)

        async with open_memory(runtime_settings) as memory:
            graph = build_graph(
                checkpointer=memory.saver,
                store=memory.store,
                llm=llm,
            )
            app.state.settings = runtime_settings
            app.state.memory = memory
            app.state.graph = graph
            try:
                yield
            finally:
                app.state.graph = None
                app.state.memory = None
                app.state.settings = None

    app = FastAPI(
        title="AegisSQL",
        description="LangGraph-powered Text-to-SQL service.",
        version="0.1.0",
        lifespan=lifespan,
    )

    @app.get("/health", tags=["system"])
    async def health_check() -> dict[str, str]:
        """Liveness endpoint; dependency readiness is enforced during startup."""
        return {"status": "ok"}

    return app
