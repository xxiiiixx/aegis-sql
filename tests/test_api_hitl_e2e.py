"""End-to-end HITL tests across FastAPI, the real LangGraph, and SQLite."""

from __future__ import annotations

import json
import sqlite3
import time
from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import MemorySaver

import aegis_sql.api.app as api_app
import aegis_sql.graph.builder as graph_builder
from aegis_sql.config import Settings
from aegis_sql.graph.nodes import generators
from aegis_sql.mcp_server import sqlite_server


@pytest.fixture
def hitl_api(tmp_path, monkeypatch):
    """Run the real graph and SQLite executor with only LLM and memory externalities replaced."""
    db_id = "approval_e2e"
    minidev = tmp_path / "minidev" / "MINIDEV"
    db_file = minidev / "dev_databases" / db_id / f"{db_id}.sqlite"
    db_file.parent.mkdir(parents=True)
    (minidev / "dev_tables.json").write_text("[]", encoding="utf-8")

    with sqlite3.connect(db_file) as connection:
        connection.execute(
            "CREATE TABLE schools (id INTEGER PRIMARY KEY, name TEXT NOT NULL)"
        )
        connection.executemany(
            "INSERT INTO schools (name) VALUES (?)",
            [("North High",), ("South High",)],
        )

    settings = Settings(
        pg_dsn="postgresql://user:pass@localhost/db",
        llm_api_key="test-key",
        aegis_data_dir=str(tmp_path),
        sql_write_enabled_db_ids=db_id,
    )

    # Point the actual schema reader and approved-write executor at this isolated fixture.
    sqlite_server._dev_tables.cache_clear()
    sqlite_server._column_descriptions.cache_clear()
    monkeypatch.setattr(sqlite_server, "get_settings", lambda: settings)
    monkeypatch.setattr(graph_builder, "get_settings", lambda: settings)
    monkeypatch.setattr(generators, "get_settings", lambda: settings)

    # One real SQL-generation call is enough when the test graph uses a single worker.
    llm = GenericFakeChatModel(messages=iter([AIMessage(content="DELETE FROM schools")]))
    monkeypatch.setattr(api_app, "ChatOpenAI", lambda **_kwargs: llm)

    @asynccontextmanager
    async def fake_open_memory(_settings):
        # Keep the actual LangGraph checkpoint/resume behavior without requiring PostgreSQL.
        yield SimpleNamespace(saver=MemorySaver(), store=None)

    monkeypatch.setattr(api_app, "open_memory", fake_open_memory)

    guard_calls = []
    original_guard_factory = graph_builder.make_guard_node

    def recording_guard_factory(limit):
        guard = original_guard_factory(limit)

        def recording_guard(state):
            result = guard(state)
            guard_calls.append(
                (
                    state.get("hitl_approved") is True,
                    result.get("approval_required"),
                    result.get("guardrail_passed"),
                )
            )
            return result

        return recording_guard

    monkeypatch.setattr(graph_builder, "make_guard_node", recording_guard_factory)

    # Keep schema discovery, SQL generation, Selector, Guard, HITL, execution, and
    # Insight real. Disable RAG and parallel candidate generation to keep this test
    # deterministic and independent of vector services.
    monkeypatch.setattr(
        api_app,
        "build_graph",
        lambda **kwargs: graph_builder.build_graph(
            **kwargs,
            enable_rag=False,
            enable_multi=False,
        ),
    )
    app = api_app.create_app(settings=settings)

    yield SimpleNamespace(
        app=app,
        db_id=db_id,
        db_file=db_file,
        guard_calls=guard_calls,
    )

    sqlite_server._dev_tables.cache_clear()
    sqlite_server._column_descriptions.cache_clear()


def _school_count(db_file):
    with sqlite3.connect(db_file) as connection:
        return connection.execute("SELECT COUNT(*) FROM schools").fetchone()[0]


def _wait_for_status(client: TestClient, thread_id: str, expected: str) -> dict:
    deadline = time.monotonic() + 5
    latest = None
    while time.monotonic() < deadline:
        response = client.get(f"/api/v1/query/{thread_id}")
        assert response.status_code == 200, response.text
        latest = response.json()
        if latest["status"] == expected:
            return latest
        if latest["status"] in {"failed", "interrupted"}:
            pytest.fail(f"Query entered unexpected terminal state: {latest}")
        time.sleep(0.01)
    pytest.fail(f"Timed out waiting for {expected}; last response: {latest}")


def _submit_delete(client: TestClient, db_id: str) -> tuple[str, dict]:
    response = client.post(
        "/api/v1/query",
        json={"db_id": db_id, "question": "Delete all schools"},
    )
    assert response.status_code == 202, response.text
    accepted = response.json()
    assert accepted["status"] == "running"
    return accepted["thread_id"], accepted


def _next_sse_event(lines):
    fields = {}
    for line in lines:
        if line.startswith("id: "):
            fields["id"] = line[4:]
        elif line.startswith("event: "):
            fields["event"] = line[7:]
        elif line.startswith("data: "):
            fields["data"] = json.loads(line[6:])
        elif not line and fields:
            return fields
    pytest.fail("SSE stream ended before the expected event")


def test_sse_stream_continues_across_approval_resume(hitl_api):
    """The event stream stays open at HITL and continues after the approval decision."""
    with TestClient(hitl_api.app) as client:
        thread_id, _accepted = _submit_delete(client, hitl_api.db_id)
        pending = _wait_for_status(client, thread_id, "awaiting_approval")
        approval = pending["approval"]

        with client.stream(
            "GET",
            f"/api/v1/query/{thread_id}/events",
            timeout=5,
        ) as response:
            assert response.status_code == 200
            lines = iter(response.iter_lines())
            seen = []
            while True:
                event = _next_sse_event(lines)
                seen.append(event["event"])
                if event["event"] == "approval.required":
                    assert event["data"]["approval"]["approval_id"] == approval["approval_id"]
                    break

            decision = client.post(
                f"/api/v1/query/{thread_id}/approval",
                json={"approval_id": approval["approval_id"], "decision": "approve"},
            )
            assert decision.status_code == 202, decision.text

            while True:
                event = _next_sse_event(lines)
                seen.append(event["event"])
                if event["event"] == "query.completed":
                    assert event["data"]["status"] == "completed"
                    break

        assert "approval.decision_submitted" in seen
        assert _school_count(hitl_api.db_file) == 0


def test_http_approval_resumes_real_graph_and_deletes_sqlite_rows(hitl_api):
    """HTTP approve resumes the persisted interrupt, re-runs Guard, and commits the DELETE."""
    with TestClient(hitl_api.app) as client:
        thread_id, accepted = _submit_delete(client, hitl_api.db_id)
        assert accepted["thread_id"] == thread_id

        pending = _wait_for_status(client, thread_id, "awaiting_approval")
        approval = pending["approval"]
        assert approval["thread_id"] == thread_id
        assert approval["db_id"] == hitl_api.db_id
        assert approval["sql"] == "DELETE FROM schools"
        assert approval["operation"] == "DELETE"
        assert _school_count(hitl_api.db_file) == 2

        decision = client.post(
            f"/api/v1/query/{thread_id}/approval",
            json={"approval_id": approval["approval_id"], "decision": "approve"},
        )
        assert decision.status_code == 202, decision.text

        completed = _wait_for_status(client, thread_id, "completed")
        assert completed["sql"] == "DELETE FROM schools"
        assert completed["operation"] == "DELETE"
        assert completed["result"]["ok"] is True
        assert completed["result"]["affected_rows"] == 2
        assert "DELETE" in completed["summary"]
        assert _school_count(hitl_api.db_file) == 0

        # First Guard call requires approval; after resume the real graph routes
        # back through Guard and only then reaches the real SQLite write executor.
        assert hitl_api.guard_calls == [
            (False, True, True),
            (True, False, True),
        ]

        replay = client.post(
            f"/api/v1/query/{thread_id}/approval",
            json={"approval_id": approval["approval_id"], "decision": "approve"},
        )
        assert replay.status_code == 409


def test_http_rejection_resumes_real_graph_without_changing_sqlite(hitl_api):
    """HTTP reject resumes the interrupt to END and never invokes the write executor."""
    with TestClient(hitl_api.app) as client:
        thread_id, _accepted = _submit_delete(client, hitl_api.db_id)
        pending = _wait_for_status(client, thread_id, "awaiting_approval")
        approval = pending["approval"]
        assert _school_count(hitl_api.db_file) == 2

        decision = client.post(
            f"/api/v1/query/{thread_id}/approval",
            json={"approval_id": approval["approval_id"], "decision": "reject"},
        )
        assert decision.status_code == 202, decision.text

        rejected = _wait_for_status(client, thread_id, "rejected")
        assert rejected["sql"] == "DELETE FROM schools"
        assert rejected["approval"] is None
        assert rejected["result"] == {}
        assert _school_count(hitl_api.db_file) == 2

        # Rejection ends at the HITL edge; Guard is not re-entered and no write occurs.
        assert hitl_api.guard_calls == [(False, True, True)]

        replay = client.post(
            f"/api/v1/query/{thread_id}/approval",
            json={"approval_id": approval["approval_id"], "decision": "reject"},
        )
        assert replay.status_code == 409
