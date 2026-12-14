"""HTTP approval API tests for thread-bound LangGraph interrupts."""

from __future__ import annotations

import hashlib
import threading
import time
from contextlib import asynccontextmanager
from types import SimpleNamespace

from fastapi.testclient import TestClient
from langgraph.types import Command

import aegis_sql.api.app as api_app
from aegis_sql.config import Settings


def _pending_checkpoint(thread_id: str):
    db_id = "custom_db"
    sql = "DELETE FROM schools"
    approval_id = hashlib.sha256(
        f"{thread_id}\0{db_id}\0{sql}".encode()
    ).hexdigest()
    values = {
        "db_id": db_id,
        "user_query": "delete test rows",
        "selected_sql": sql,
        "sql_operation": "DELETE",
        "approval_required": True,
        "hitl_approved": False,
        "pending_approval_sql": sql,
        "pending_approval_db_id": db_id,
        "approved_sql": "",
        "approved_db_id": "",
        "exec_result": {},
        "exec_error": None,
    }
    interrupt = SimpleNamespace(
        value={
            "type": "approve_sql",
            "thread_id": thread_id,
            "approval_id": approval_id,
            "db_id": db_id,
            "sql": sql,
            "operation": "DELETE",
            "reason": "DELETE 等待人工审批",
        }
    )
    snapshot = SimpleNamespace(
        values=values,
        next=("hitl",),
        tasks=[SimpleNamespace(interrupts=[interrupt])],
    )
    return approval_id, snapshot


class ApprovalGraph:
    def __init__(self, thread_id: str):
        self.thread_id = thread_id
        self.approval_id, self.snapshot = _pending_checkpoint(thread_id)
        self.config = {"configurable": {"thread_id": thread_id}}
        self.command = None
        self.finished = threading.Event()

    async def aget_state(self, config):
        if config != self.config:
            return SimpleNamespace(values={}, next=(), tasks=())
        return self.snapshot

    async def astream_events(self, command, config, version):
        assert version == "v2"
        assert config == self.config
        assert isinstance(command, Command)
        self.command = command
        yield {"event": "on_chain_start", "metadata": {"langgraph_node": "hitl"}}
        approved = command.resume["approved"]
        values = dict(self.snapshot.values)
        values["hitl_approved"] = approved
        if approved:
            values.update(
                {
                    "approval_required": False,
                    "approved_sql": values["pending_approval_sql"],
                    "approved_db_id": values["pending_approval_db_id"],
                    "exec_result": {"ok": True, "affected_rows": 1, "rows": []},
                    "exec_error": None,
                    "insight_summary": "写操作已执行。",
                }
            )
        self.snapshot = SimpleNamespace(values=values, next=(), tasks=())
        yield {
            "event": "on_chain_end",
            "metadata": {"langgraph_node": "hitl"},
            "data": {"output": values},
        }
        self.finished.set()


def _wait_for_job_cleanup(app, thread_id):
    deadline = time.monotonic() + 2
    while thread_id in app.state.query_jobs and time.monotonic() < deadline:
        time.sleep(0.01)
    assert thread_id not in app.state.query_jobs


def _make_app(monkeypatch, tmp_path, graph):
    settings = Settings(
        pg_dsn="postgresql://user:pass@localhost/db",
        llm_api_key="test-key",
        aegis_data_dir=str(tmp_path),
    )
    memory = SimpleNamespace(saver=object(), store=object())

    @asynccontextmanager
    async def fake_open_memory(_settings):
        yield memory

    monkeypatch.setattr(api_app, "open_memory", fake_open_memory)
    monkeypatch.setattr(api_app, "ChatOpenAI", lambda **_kwargs: object())
    monkeypatch.setattr(api_app, "build_graph", lambda **_kwargs: graph)
    return api_app.create_app(settings=settings)


def test_approval_endpoint_resumes_exact_pending_write(monkeypatch, tmp_path):
    thread_id = "11111111-1111-4111-8111-111111111111"
    graph = ApprovalGraph(thread_id)
    app = _make_app(monkeypatch, tmp_path, graph)

    with TestClient(app) as client:
        pending = client.get(f"/api/v1/query/{thread_id}")
        assert pending.status_code == 200
        assert pending.json()["status"] == "awaiting_approval"
        assert pending.json()["approval"]["thread_id"] == thread_id
        assert pending.json()["approval"]["approval_id"] == graph.approval_id

        response = client.post(
            f"/api/v1/query/{thread_id}/approval",
            json={"approval_id": graph.approval_id, "decision": "approve"},
        )

        assert response.status_code == 202
        assert response.headers["location"] == f"/api/v1/query/{thread_id}"
        assert response.json()["status"] == "running"
        assert graph.finished.wait(timeout=2)
        _wait_for_job_cleanup(app, thread_id)
        assert graph.command.resume == {
            "approved": True,
            "approval_id": graph.approval_id,
        }

        status = client.get(f"/api/v1/query/{thread_id}")
        assert status.status_code == 200
        assert status.json()["status"] == "completed"
        assert status.json()["result"]["affected_rows"] == 1


def test_approval_endpoint_rejects_without_executing(monkeypatch, tmp_path):
    thread_id = "22222222-2222-4222-8222-222222222222"
    graph = ApprovalGraph(thread_id)
    app = _make_app(monkeypatch, tmp_path, graph)

    with TestClient(app) as client:
        response = client.post(
            f"/api/v1/query/{thread_id}/approval",
            json={"approval_id": graph.approval_id, "decision": "reject"},
        )

        assert response.status_code == 202
        assert graph.finished.wait(timeout=2)
        _wait_for_job_cleanup(app, thread_id)
        assert graph.command.resume == {
            "approved": False,
            "approval_id": graph.approval_id,
        }

        status = client.get(f"/api/v1/query/{thread_id}")
        assert status.status_code == 200
        assert status.json()["status"] == "rejected"
        assert status.json()["result"] == {}


def test_approval_endpoint_rejects_wrong_approval_id(monkeypatch, tmp_path):
    thread_id = "33333333-3333-4333-8333-333333333333"
    graph = ApprovalGraph(thread_id)
    app = _make_app(monkeypatch, tmp_path, graph)

    with TestClient(app) as client:
        response = client.post(
            f"/api/v1/query/{thread_id}/approval",
            json={"approval_id": "0" * 64, "decision": "approve"},
        )

        assert response.status_code == 409
        assert graph.command is None


def test_approval_endpoint_is_scoped_to_checkpoint_thread(monkeypatch, tmp_path):
    thread_id = "44444444-4444-4444-8444-444444444444"
    other_thread_id = "55555555-5555-4555-8555-555555555555"
    graph = ApprovalGraph(thread_id)
    app = _make_app(monkeypatch, tmp_path, graph)

    with TestClient(app) as client:
        response = client.post(
            f"/api/v1/query/{other_thread_id}/approval",
            json={"approval_id": graph.approval_id, "decision": "approve"},
        )

        assert response.status_code == 404
        assert graph.command is None


def test_approval_endpoint_rejects_replay_after_decision(monkeypatch, tmp_path):
    thread_id = "66666666-6666-4666-8666-666666666666"
    graph = ApprovalGraph(thread_id)
    app = _make_app(monkeypatch, tmp_path, graph)

    with TestClient(app) as client:
        first = client.post(
            f"/api/v1/query/{thread_id}/approval",
            json={"approval_id": graph.approval_id, "decision": "approve"},
        )
        assert first.status_code == 202
        assert graph.finished.wait(timeout=2)
        _wait_for_job_cleanup(app, thread_id)

        replay = client.post(
            f"/api/v1/query/{thread_id}/approval",
            json={"approval_id": graph.approval_id, "decision": "approve"},
        )
        assert replay.status_code == 409



def test_approval_endpoint_does_not_accept_client_sql(monkeypatch, tmp_path):
    thread_id = "77777777-7777-4777-8777-777777777777"
    graph = ApprovalGraph(thread_id)
    app = _make_app(monkeypatch, tmp_path, graph)

    with TestClient(app) as client:
        response = client.post(
            f"/api/v1/query/{thread_id}/approval",
            json={
                "approval_id": graph.approval_id,
                "decision": "approve",
                "sql": "DELETE FROM another_table",
            },
        )

        assert response.status_code == 422
        assert graph.command is None
