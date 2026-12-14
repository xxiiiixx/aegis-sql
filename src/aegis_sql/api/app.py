"""FastAPI application, background query jobs, and process-wide resource lifecycle."""

from __future__ import annotations

import asyncio
import hmac
import logging
from collections.abc import AsyncIterator, Iterable
from contextlib import asynccontextmanager
from typing import Any, Literal
from uuid import UUID, uuid4

from fastapi import FastAPI, HTTPException, Request, Response
from langchain_openai import ChatOpenAI
from langgraph.types import Command
from pydantic import BaseModel, ConfigDict, Field, field_validator

from aegis_sql.config import Settings, get_settings
from aegis_sql.dataset import minidev_root, sqlite_database_path, validate_db_id
from aegis_sql.graph.builder import build_graph
from aegis_sql.graph.state import new_state
from aegis_sql.memory import open_memory

logger = logging.getLogger(__name__)

QueryStatus = Literal[
    "running", "completed", "failed", "awaiting_approval", "interrupted", "rejected"
]


class QueryRequest(BaseModel):
    """Public input contract; graph state and approval fields are never client-controlled."""

    model_config = ConfigDict(extra="forbid")

    db_id: str = Field(min_length=1, max_length=128)
    question: str = Field(min_length=1, max_length=4000)
    evidence: str = Field(default="", max_length=4000)

    @field_validator("db_id")
    @classmethod
    def validate_database_id(cls, value: str) -> str:
        return validate_db_id(value)

    @field_validator("question")
    @classmethod
    def normalize_question(cls, value: str) -> str:
        question = value.strip()
        if not question:
            raise ValueError("question must not be blank")
        return question

    @field_validator("evidence")
    @classmethod
    def normalize_evidence(cls, value: str) -> str:
        return value.strip()


class ApprovalInfo(BaseModel):
    """A pending graph interrupt bound to one thread, database, and SQL statement."""

    thread_id: str | None = None
    approval_id: str
    db_id: str
    sql: str
    operation: str
    reason: str | None = None


class ApprovalDecisionRequest(BaseModel):
    """A decision for the exact approval currently pending on a query thread."""

    model_config = ConfigDict(extra="forbid")

    approval_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    decision: Literal["approve", "reject"]


class QueryResponse(BaseModel):
    """Stable public view of a query checkpoint; internal graph state stays private."""

    thread_id: str
    status: QueryStatus
    db_id: str
    question: str
    sql: str | None = None
    operation: str | None = None
    result: dict[str, Any] | None = None
    summary: str | None = None
    chart: dict[str, Any] | None = None
    error: str | None = None
    approval: ApprovalInfo | None = None


def _interrupt_values(interrupts: Iterable[Any]) -> list[dict[str, Any]]:
    """Extract serializable interrupt payloads from LangGraph result or task objects."""
    values = []
    for item in interrupts:
        value = getattr(item, "value", None)
        if value is None and isinstance(item, dict):
            value = item.get("value", item)
        if isinstance(value, dict):
            values.append(value)
    return values


def _snapshot_interrupts(snapshot: Any) -> list[Any]:
    """Collect interrupts from a persisted LangGraph state snapshot."""
    interrupts = []
    for task in getattr(snapshot, "tasks", ()) or ():
        interrupts.extend(getattr(task, "interrupts", ()) or ())
    return interrupts


def _query_response(
    thread_id: str,
    state: dict[str, Any],
    *,
    interrupts: Iterable[Any] = (),
    next_nodes: Iterable[str] = (),
    running: bool = False,
) -> QueryResponse:
    """Map internal graph state to the versioned HTTP response contract."""
    interrupt_payloads = _interrupt_values(interrupts)
    approval_payload = next(
        (item for item in interrupt_payloads if item.get("type") == "approve_sql"),
        None,
    )
    approval = (
        ApprovalInfo(
            **{
                key: approval_payload.get(key)
                for key in ("thread_id", "approval_id", "db_id", "sql", "operation", "reason")
            }
        )
        if approval_payload
        else None
    )

    result = state.get("exec_result")
    if running:
        status: QueryStatus = "running"
        approval = None
    elif approval is not None:
        status = "awaiting_approval"
    elif interrupt_payloads:
        status = "interrupted"
    elif tuple(next_nodes):
        # The checkpoint has pending graph nodes but no live worker in this process.
        status = "interrupted"
    elif (
        state.get("approval_required") is True
        and state.get("hitl_approved") is not True
        and state.get("pending_approval_sql")
    ):
        status = "rejected"
    elif state.get("exec_error") or (isinstance(result, dict) and result.get("ok") is False):
        status = "failed"
    elif isinstance(result, dict) and result.get("ok") is True:
        status = "completed"
    else:
        status = "failed"

    return QueryResponse(
        thread_id=thread_id,
        status=status,
        db_id=state.get("db_id", ""),
        question=state.get("user_query") or state.get("rewritten_query", ""),
        sql=state.get("selected_sql") or None,
        operation=state.get("sql_operation") or None,
        result=result if isinstance(result, dict) else None,
        summary=state.get("insight_summary") or None,
        chart=state.get("echarts_option"),
        error=state.get("exec_error"),
        approval=approval,
    )


async def _run_query(app: FastAPI, thread_id: str, graph_input: dict, config: dict) -> None:
    """Run one graph in the background; durable graph state is written by the checkpointer."""
    job = app.state.query_jobs[thread_id]
    try:
        await app.state.graph.ainvoke(graph_input, config=config)
    except asyncio.CancelledError:
        job["error"] = "Query cancelled because the service is shutting down"
        raise
    except Exception:
        logger.exception("Query graph failed (thread_id=%s)", thread_id)
        job["error"] = "Query execution failed"
    else:
        # Completed and interrupted runs are both represented by the LangGraph checkpoint.
        app.state.query_jobs.pop(thread_id, None)
    finally:
        job["task"] = None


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
            app.state.query_jobs = {}
            app.state.query_locks = {}
            try:
                yield
            finally:
                pending = [
                    job["task"]
                    for job in app.state.query_jobs.values()
                    if job.get("task") is not None and not job["task"].done()
                ]
                for task in pending:
                    task.cancel()
                if pending:
                    await asyncio.gather(*pending, return_exceptions=True)
                app.state.query_jobs.clear()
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

    @app.post(
        "/api/v1/query",
        response_model=QueryResponse,
        status_code=202,
        tags=["query"],
        summary="Start a Text-to-SQL query",
    )
    async def submit_query(
        payload: QueryRequest, request: Request, response: Response
    ) -> QueryResponse:
        """Schedule one query with a server-generated, isolated LangGraph thread."""
        runtime_settings: Settings = request.app.state.settings
        try:
            sqlite_database_path(minidev_root(runtime_settings.aegis_data_dir), payload.db_id)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail="Database not found") from exc

        thread_id = str(uuid4())
        config = {"configurable": {"thread_id": thread_id}}
        request.app.state.query_jobs[thread_id] = {
            "db_id": payload.db_id,
            "question": payload.question,
            "task": None,
            "error": None,
            "phase": "running",
        }
        try:
            task = asyncio.create_task(
                _run_query(
                    request.app,
                    thread_id,
                    new_state(payload.db_id, payload.question, payload.evidence),
                    config,
                ),
                name=f"aegis-query-{thread_id}",
            )
        except Exception:
            request.app.state.query_jobs.pop(thread_id, None)
            logger.exception("Could not schedule query (thread_id=%s)", thread_id)
            raise HTTPException(status_code=503, detail="Query service is unavailable") from None

        request.app.state.query_jobs[thread_id]["task"] = task
        response.headers["Location"] = f"/api/v1/query/{thread_id}"
        return QueryResponse(
            thread_id=thread_id,
            status="running",
            db_id=payload.db_id,
            question=payload.question,
        )

    @app.get(
        "/api/v1/query/{thread_id}",
        response_model=QueryResponse,
        tags=["query"],
        summary="Get a query checkpoint and its current status",
    )
    async def get_query(thread_id: UUID, request: Request) -> QueryResponse:
        """Read the persisted state, falling back to the live job before its first checkpoint."""
        thread_key = str(thread_id)
        job = request.app.state.query_jobs.get(thread_key)
        config = {"configurable": {"thread_id": thread_key}}
        try:
            snapshot = await request.app.state.graph.aget_state(config)
        except Exception:
            logger.exception("Query state lookup failed (thread_id=%s)", thread_id)
            raise HTTPException(status_code=500, detail="Unable to read query state") from None

        if not snapshot.values:
            if job is None:
                raise HTTPException(status_code=404, detail="Query not found")
            task = job.get("task")
            running = task is not None and not task.done()
            error = job.get("error")
            return QueryResponse(
                thread_id=thread_key,
                status="failed" if error or not running else "running",
                db_id=job["db_id"],
                question=job["question"],
                error=error or (None if running else "Query did not produce a checkpoint"),
            )

        task = job.get("task") if job else None
        running = task is not None and not task.done()
        response = _query_response(
            thread_key,
            snapshot.values,
            interrupts=_snapshot_interrupts(snapshot),
            next_nodes=snapshot.next,
            running=running,
        )
        if job and job.get("error"):
            response = response.model_copy(update={"status": "failed", "error": job["error"]})
        return response

    @app.post(
        "/api/v1/query/{thread_id}/approval",
        response_model=QueryResponse,
        status_code=202,
        tags=["query"],
        summary="Approve or reject a pending SQL write",
    )
    async def decide_approval(
        thread_id: UUID,
        payload: ApprovalDecisionRequest,
        request: Request,
        response: Response,
    ) -> QueryResponse:
        """Resume only the exact SQL approval interrupt stored on this thread."""
        thread_key = str(thread_id)
        lock = request.app.state.query_locks.setdefault(thread_key, asyncio.Lock())

        async with lock:
            job = request.app.state.query_jobs.get(thread_key)
            task = job.get("task") if job else None
            if task is not None and not task.done():
                raise HTTPException(status_code=409, detail="Query is still running")

            config = {"configurable": {"thread_id": thread_key}}
            try:
                snapshot = await request.app.state.graph.aget_state(config)
            except Exception:
                logger.exception("Approval state lookup failed (thread_id=%s)", thread_id)
                raise HTTPException(
                    status_code=500, detail="Unable to read approval state"
                ) from None

            if not snapshot.values:
                raise HTTPException(status_code=404, detail="Query not found")

            state = snapshot.values
            pending = [
                item
                for item in _interrupt_values(_snapshot_interrupts(snapshot))
                if item.get("type") == "approve_sql"
            ]
            if len(pending) != 1:
                raise HTTPException(status_code=409, detail="Query is not waiting for SQL approval")

            approval = pending[0]
            approval_id = approval.get("approval_id")
            if (
                not isinstance(approval_id, str)
                or not hmac.compare_digest(approval_id, payload.approval_id)
                or approval.get("thread_id") != thread_key
                or approval.get("db_id") != state.get("db_id")
                or approval.get("db_id") != state.get("pending_approval_db_id")
                or approval.get("sql") != state.get("selected_sql")
                or approval.get("sql") != state.get("pending_approval_sql")
                or approval.get("operation") != state.get("sql_operation")
                or state.get("approval_required") is not True
            ):
                raise HTTPException(
                    status_code=409,
                    detail="Approval does not match the pending SQL on this thread",
                )

            job = {
                "db_id": state.get("db_id", ""),
                "question": state.get("user_query") or state.get("rewritten_query", ""),
                "task": None,
                "error": None,
                "phase": "resuming",
            }
            request.app.state.query_jobs[thread_key] = job
            resume = Command(
                resume={
                    "approved": payload.decision == "approve",
                    "approval_id": approval_id,
                }
            )
            try:
                task = asyncio.create_task(
                    _run_query(request.app, thread_key, resume, config),
                    name=f"aegis-query-resume-{thread_key}",
                )
            except Exception:
                request.app.state.query_jobs.pop(thread_key, None)
                logger.exception("Could not resume query (thread_id=%s)", thread_id)
                raise HTTPException(
                    status_code=503, detail="Query service is unavailable"
                ) from None

            job["task"] = task
            response.headers["Location"] = f"/api/v1/query/{thread_key}"
            return QueryResponse(
                thread_id=thread_key,
                status="running",
                db_id=job["db_id"],
                question=job["question"],
                sql=state.get("selected_sql") or None,
                operation=state.get("sql_operation") or None,
            )

    return app
