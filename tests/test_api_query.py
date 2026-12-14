"""HTTP query API tests with an isolated LangGraph stub."""

from __future__ import annotations

import asyncio
import threading
import time
from contextlib import asynccontextmanager
from types import SimpleNamespace

from fastapi.testclient import TestClient

import aegis_sql.api.app as api_app
from aegis_sql.config import Settings


class StubGraph:
    def __init__(self, outcome):
        self.outcome = outcome
        self.input_state = None
        self.config = None
        self.finished = threading.Event()
        self.snapshot = SimpleNamespace(values={}, next=(), tasks=())

    async def astream_events(self, state, config, version):
        assert version == "v2"
        self.input_state = state
        self.config = config
        yield {"event": "on_chain_start", "metadata": {"langgraph_node": "selector"}}
        yield {
            "event": "on_chain_end",
            "metadata": {"langgraph_node": "selector"},
            "data": {"output": self.outcome},
        }
        result = {**state, **self.outcome}
        interrupts = result.get("__interrupt__", ())
        tasks = [SimpleNamespace(interrupts=interrupts)] if interrupts else []
        self.snapshot = SimpleNamespace(
            values={key: value for key, value in result.items() if key != "__interrupt__"},
            next=("hitl",) if interrupts else (),
            tasks=tasks,
        )
        self.finished.set()

    async def aget_state(self, config):
        if self.config is not None:
            assert config == self.config
        return self.snapshot


class SlowStubGraph(StubGraph):
    async def astream_events(self, state, config, version):
        await asyncio.sleep(0.2)
        async for event in super().astream_events(state, config, version):
            yield event


class BlockingStubGraph(StubGraph):
    def __init__(self):
        super().__init__({})
        self.cancelled = threading.Event()
        self.started = threading.Event()

    async def astream_events(self, state, config, version):
        self.input_state = state
        self.config = config
        self.started.set()
        try:
            await asyncio.Event().wait()
            yield {}
        except asyncio.CancelledError:
            self.cancelled.set()
            raise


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


def _add_database(tmp_path, db_id="sample_db"):
    path = tmp_path / "minidev" / "MINIDEV" / "dev_databases" / db_id / f"{db_id}.sqlite"
    path.parent.mkdir(parents=True)
    path.touch()
    return path


def _wait_for_job_cleanup(app, thread_id):
    deadline = time.monotonic() + 2
    while thread_id in app.state.query_jobs and time.monotonic() < deadline:
        time.sleep(0.01)
    assert thread_id not in app.state.query_jobs


def test_get_databases_lists_only_available_sqlite_files(monkeypatch, tmp_path):
    _add_database(tmp_path, "zebra_custom")
    _add_database(tmp_path, "california_schools")
    (tmp_path / "minidev" / "MINIDEV" / "dev_databases" / "missing_file").mkdir()

    invalid_id = tmp_path / "minidev" / "MINIDEV" / "dev_databases" / "not-valid"
    invalid_id.mkdir()
    (invalid_id / "not-valid.sqlite").touch()

    app = _make_app(monkeypatch, tmp_path, StubGraph({}))

    with TestClient(app) as client:
        response = client.get("/api/v1/databases")

    assert response.status_code == 200
    assert response.json() == {"databases": ["california_schools", "zebra_custom"]}


def test_post_query_returns_task_id_and_get_reads_checkpoint(monkeypatch, tmp_path):
    _add_database(tmp_path)
    graph = StubGraph(
        {
            "selected_sql": "SELECT COUNT(*) AS n FROM schools",
            "sql_operation": "SELECT",
            "exec_result": {
                "ok": True,
                "columns": ["n"],
                "rows": [[3]],
                "row_count": 1,
                "truncated": False,
                "elapsed_ms": 1.2,
            },
            "exec_error": None,
            "insight_summary": "共有 3 所学校。",
            "echarts_option": None,
        }
    )
    app = _make_app(monkeypatch, tmp_path, graph)

    with TestClient(app) as client:
        response = client.post(
            "/api/v1/query",
            json={
                "db_id": "sample_db",
                "question": "  How many schools?  ",
                "evidence": "  use official count  ",
            },
        )

        assert response.status_code == 202
        accepted = response.json()
        assert accepted["status"] == "running"
        assert accepted["db_id"] == "sample_db"
        assert accepted["question"] == "How many schools?"
        assert accepted["sql"] is None
        assert response.headers["location"] == f"/api/v1/query/{accepted['thread_id']}"
        assert graph.finished.wait(timeout=2)
        _wait_for_job_cleanup(app, accepted["thread_id"])
        assert graph.config == {"configurable": {"thread_id": accepted["thread_id"]}}
        assert graph.input_state["evidence"] == "use official count"

        status = client.get(f"/api/v1/query/{accepted['thread_id']}")
        assert status.status_code == 200
        body = status.json()
        assert body["status"] == "completed"
        assert body["sql"] == "SELECT COUNT(*) AS n FROM schools"
        assert body["result"]["rows"] == [[3]]
        assert body["summary"] == "共有 3 所学校。"
        assert body["approval"] is None


def test_get_query_reports_running_before_first_checkpoint(monkeypatch, tmp_path):
    _add_database(tmp_path)
    graph = SlowStubGraph(
        {
            "selected_sql": "SELECT 1",
            "sql_operation": "SELECT",
            "exec_result": {"ok": True, "columns": ["1"], "rows": [[1]], "row_count": 1},
        }
    )
    app = _make_app(monkeypatch, tmp_path, graph)

    with TestClient(app) as client:
        accepted = client.post(
            "/api/v1/query",
            json={"db_id": "sample_db", "question": "select one"},
        )
        assert accepted.status_code == 202
        thread_id = accepted.json()["thread_id"]

        running = client.get(f"/api/v1/query/{thread_id}")
        assert running.status_code == 200
        assert running.json()["status"] == "running"

        assert graph.finished.wait(timeout=2)
        _wait_for_job_cleanup(app, thread_id)
        completed = client.get(f"/api/v1/query/{thread_id}")
        assert completed.json()["status"] == "completed"


def test_query_rejects_path_traversal_and_unknown_database(monkeypatch, tmp_path):
    graph = StubGraph({})
    app = _make_app(monkeypatch, tmp_path, graph)

    with TestClient(app) as client:
        invalid_id = client.post(
            "/api/v1/query",
            json={"db_id": "../outside", "question": "list tables"},
        )
        assert invalid_id.status_code == 422

        unknown_db = client.post(
            "/api/v1/query",
            json={"db_id": "missing_db", "question": "list tables"},
        )
        assert unknown_db.status_code == 404
        assert graph.input_state is None


def test_query_rejects_blank_question_and_extra_graph_fields(monkeypatch, tmp_path):
    _add_database(tmp_path)
    graph = StubGraph({})
    app = _make_app(monkeypatch, tmp_path, graph)

    with TestClient(app) as client:
        blank = client.post(
            "/api/v1/query",
            json={"db_id": "sample_db", "question": "   "},
        )
        assert blank.status_code == 422

        injected = client.post(
            "/api/v1/query",
            json={
                "db_id": "sample_db",
                "question": "delete rows",
                "hitl_approved": True,
                "approved_sql": "DELETE FROM schools",
            },
        )
        assert injected.status_code == 422
        assert graph.input_state is None


def test_query_reports_pending_hitl_without_approving_it(monkeypatch, tmp_path):
    _add_database(tmp_path)
    approval = {
        "type": "approve_sql",
        "approval_id": "approval-token",
        "db_id": "sample_db",
        "sql": "DELETE FROM schools",
        "operation": "DELETE",
        "reason": "DELETE 等待人工审批",
    }
    interrupt = SimpleNamespace(value=approval)
    graph = StubGraph(
        {
            "selected_sql": "DELETE FROM schools",
            "sql_operation": "DELETE",
            "exec_error": None,
            "__interrupt__": [interrupt],
        }
    )
    app = _make_app(monkeypatch, tmp_path, graph)

    with TestClient(app) as client:
        accepted = client.post(
            "/api/v1/query",
            json={"db_id": "sample_db", "question": "delete all schools"},
        )
        assert accepted.status_code == 202
        thread_id = accepted.json()["thread_id"]
        assert graph.finished.wait(timeout=2)
        _wait_for_job_cleanup(app, thread_id)

        status = client.get(f"/api/v1/query/{thread_id}")
        assert status.status_code == 200
        body = status.json()
        assert body["status"] == "awaiting_approval"
        assert body["approval"]["approval_id"] == "approval-token"
        assert body["approval"]["sql"] == "DELETE FROM schools"


def test_query_reports_graph_execution_failure(monkeypatch, tmp_path):
    _add_database(tmp_path)
    graph = StubGraph(
        {
            "selected_sql": "SELECT missing FROM schools",
            "sql_operation": "SELECT",
            "exec_result": {"ok": False, "error": "OperationalError: no such column"},
            "exec_error": "OperationalError: no such column",
            "insight_summary": "未能得到有效结果。",
        }
    )
    app = _make_app(monkeypatch, tmp_path, graph)

    with TestClient(app) as client:
        accepted = client.post(
            "/api/v1/query",
            json={"db_id": "sample_db", "question": "select missing"},
        )
        assert accepted.status_code == 202
        thread_id = accepted.json()["thread_id"]
        assert graph.finished.wait(timeout=2)
        _wait_for_job_cleanup(app, thread_id)

        response = client.get(f"/api/v1/query/{thread_id}")
        assert response.status_code == 200
        assert response.json()["status"] == "failed"
        assert response.json()["error"] == "OperationalError: no such column"


def test_get_query_returns_404_for_unknown_thread(monkeypatch, tmp_path):
    graph = StubGraph({})
    app = _make_app(monkeypatch, tmp_path, graph)

    with TestClient(app) as client:
        response = client.get("/api/v1/query/00000000-0000-0000-0000-000000000001")
        assert response.status_code == 404


def test_get_query_rejects_invalid_thread_id(monkeypatch, tmp_path):
    graph = StubGraph({})
    app = _make_app(monkeypatch, tmp_path, graph)

    with TestClient(app) as client:
        response = client.get("/api/v1/query/not-a-uuid")
        assert response.status_code == 422




def test_sse_replays_query_events_and_resumes_after_last_event_id(monkeypatch, tmp_path):
    _add_database(tmp_path)
    graph = StubGraph(
        {
            "selected_sql": "SELECT 1",
            "sql_operation": "SELECT",
            "exec_result": {"ok": True, "columns": ["1"], "rows": [[1]], "row_count": 1},
        }
    )
    app = _make_app(monkeypatch, tmp_path, graph)

    with TestClient(app) as client:
        accepted = client.post(
            "/api/v1/query",
            json={"db_id": "sample_db", "question": "select one"},
        )
        thread_id = accepted.json()["thread_id"]
        assert graph.finished.wait(timeout=2)
        _wait_for_job_cleanup(app, thread_id)

        events = client.get(f"/api/v1/query/{thread_id}/events")
        assert events.status_code == 200
        assert events.headers["content-type"].startswith("text/event-stream")
        assert "event: query.started" in events.text
        assert "event: graph.node.started" in events.text
        assert "event: graph.node.completed" in events.text
        assert "event: query.completed" in events.text

        replay = client.get(
            f"/api/v1/query/{thread_id}/events",
            headers={"Last-Event-ID": "1"},
        )
        assert replay.status_code == 200
        assert "event: query.started" not in replay.text
        assert "event: query.completed" in replay.text
        assert all(
            int(line.removeprefix("id: ").strip()) > 1
            for line in replay.text.splitlines()
            if line.startswith("id: ")
        )


def test_sse_rebuilds_snapshot_when_process_event_history_is_missing(monkeypatch, tmp_path):
    _add_database(tmp_path)
    graph = StubGraph(
        {
            "selected_sql": "SELECT 1",
            "sql_operation": "SELECT",
            "exec_result": {"ok": True, "columns": ["1"], "rows": [[1]], "row_count": 1},
        }
    )
    app = _make_app(monkeypatch, tmp_path, graph)

    with TestClient(app) as client:
        accepted = client.post(
            "/api/v1/query",
            json={"db_id": "sample_db", "question": "select one"},
        )
        thread_id = accepted.json()["thread_id"]
        assert graph.finished.wait(timeout=2)
        _wait_for_job_cleanup(app, thread_id)
        app.state.query_events.pop(thread_id)

        response = client.get(
            f"/api/v1/query/{thread_id}/events",
            headers={"Last-Event-ID": "99"},
        )
        assert response.status_code == 200
        assert "event: query.resync" in response.text
        assert '"status":"completed"' in response.text


def test_sse_rejects_invalid_last_event_id(monkeypatch, tmp_path):
    app = _make_app(monkeypatch, tmp_path, StubGraph({}))
    with TestClient(app) as client:
        response = client.get(
            "/api/v1/query/00000000-0000-0000-0000-000000000001/events",
            headers={"Last-Event-ID": "not-a-number"},
        )
        assert response.status_code == 400

def test_lifespan_cancels_in_flight_query_jobs(monkeypatch, tmp_path):
    _add_database(tmp_path)
    graph = BlockingStubGraph()
    app = _make_app(monkeypatch, tmp_path, graph)

    with TestClient(app) as client:
        response = client.post(
            "/api/v1/query",
            json={"db_id": "sample_db", "question": "a long query"},
        )
        assert response.status_code == 202
        assert graph.started.wait(timeout=2)

    assert graph.cancelled.wait(timeout=2)
