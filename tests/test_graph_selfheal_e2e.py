"""End-to-end tests for Reflection self-healing through the real LangGraph and SQLite."""

from __future__ import annotations

import sqlite3
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage

import aegis_sql.graph.builder as graph_builder
import aegis_sql.graph.edges as graph_edges
from aegis_sql.config import Settings
from aegis_sql.graph.state import new_state
from aegis_sql.mcp_server import sqlite_server


class _ScriptedLLM:
    """Return deterministic SQL / reflection / insight responses without an API call."""

    def __init__(self, *responses: str):
        self._responses = iter(responses)
        self.prompts = []

    async def ainvoke(self, messages):
        self.prompts.append(messages)
        return AIMessage(content=next(self._responses))


@pytest.fixture
def selfheal_env(tmp_path, monkeypatch):
    """Build the real graph against an isolated SQLite database and record node visits."""
    db_id = "selfheal_e2e"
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
        aegis_data_dir=str(tmp_path),
        sql_hard_limit=100,
        max_retry=1,
    )
    sqlite_server._dev_tables.cache_clear()
    sqlite_server._column_descriptions.cache_clear()
    monkeypatch.setattr(sqlite_server, "get_settings", lambda: settings)
    monkeypatch.setattr(graph_builder, "get_settings", lambda: settings)
    monkeypatch.setattr(graph_edges, "get_settings", lambda: settings)

    guard_calls = []
    execute_calls = []
    original_guard_factory = graph_builder.make_guard_node
    original_execute_factory = graph_builder.make_execute_node

    def recording_guard_factory(limit):
        guard = original_guard_factory(limit)

        def recording_guard(state):
            result = guard(state)
            guard_calls.append(
                {
                    "sql": state.get("selected_sql"),
                    "passed": result.get("guardrail_passed"),
                    "error": result.get("exec_error"),
                }
            )
            return result

        return recording_guard

    def recording_execute_factory(*args, **kwargs):
        execute = original_execute_factory(*args, **kwargs)

        def recording_execute(state):
            result = execute(state)
            execute_calls.append(
                {
                    "sql": state["selected_sql"],
                    "ok": result["exec_result"].get("ok"),
                    "error": result.get("exec_error"),
                }
            )
            return result

        return recording_execute

    monkeypatch.setattr(graph_builder, "make_guard_node", recording_guard_factory)
    monkeypatch.setattr(graph_builder, "make_execute_node", recording_execute_factory)

    def build(llm):
        guard_calls.clear()
        execute_calls.clear()
        return graph_builder.build_graph(
            llm=llm,
            enable_rag=False,
            enable_multi=False,
            enable_selfheal=True,
        )

    yield SimpleNamespace(
        db_id=db_id,
        db_file=db_file,
        build=build,
        guard_calls=guard_calls,
        execute_calls=execute_calls,
    )

    sqlite_server._dev_tables.cache_clear()
    sqlite_server._column_descriptions.cache_clear()


async def test_real_graph_reflects_runtime_sqlite_error_and_recovers(selfheal_env):
    """A real SQLite runtime error is reflected, re-guarded, and then really executed."""
    bad_sql = "SELECT abs(-9223372036854775808) AS value FROM schools"
    fixed_sql = "SELECT COUNT(*) AS school_count FROM schools"
    llm = _ScriptedLLM(
        bad_sql,
        fixed_sql,
        "schools 表中共有 2 条记录。",
    )
    graph = selfheal_env.build(llm)

    result = await graph.ainvoke(
        new_state(selfheal_env.db_id, "Count all schools")
    )

    assert result["retry_count"] == 1
    assert result["exec_error"] is None
    assert result["exec_result"]["ok"] is True
    assert result["exec_result"]["columns"] == ["school_count"]
    assert result["exec_result"]["rows"] == [[2]]
    assert result["exec_result"]["row_count"] == 1
    assert result["insight_summary"] == "schools 表中共有 2 条记录。"

    # Both the original SQL and the reflected SQL must pass the real Guard.
    assert len(selfheal_env.guard_calls) == 2
    assert all(call["passed"] is True for call in selfheal_env.guard_calls)
    assert "abs(" in selfheal_env.guard_calls[0]["sql"].casefold()
    assert "count(" in selfheal_env.guard_calls[1]["sql"].casefold()

    # The first execution failed in SQLite; the corrected query returned real rows.
    assert len(selfheal_env.execute_calls) == 2
    assert selfheal_env.execute_calls[0]["ok"] is False
    assert "integer overflow" in selfheal_env.execute_calls[0]["error"].casefold()
    assert selfheal_env.execute_calls[1]["ok"] is True
    assert "count(" in selfheal_env.execute_calls[1]["sql"].casefold()

    # The Reflection prompt must contain the actual database error and failed SQL.
    reflection_prompt = str(llm.prompts[1])
    assert "integer overflow" in reflection_prompt.casefold()
    assert "abs(-9223372036854775808)" in reflection_prompt.casefold()
    assert "from schools" in reflection_prompt.casefold()
    assert len(llm.prompts) == 3  # generation, reflection, final Insight


async def test_real_graph_stops_after_configured_selfheal_retry_limit(selfheal_env):
    """Repeated runtime failures reach fallback after one reflection, not an infinite loop."""
    bad_sql = "SELECT abs(-9223372036854775808) AS value FROM schools"
    llm = _ScriptedLLM(bad_sql, bad_sql)
    graph = selfheal_env.build(llm)

    result = await graph.ainvoke(
        new_state(selfheal_env.db_id, "Run a query that keeps failing")
    )

    assert result["retry_count"] == 1
    assert result["exec_result"]["ok"] is False
    assert "integer overflow" in result["exec_error"].casefold()
    assert "未能得到有效结果" in result["insight_summary"]

    # One initial attempt + one retry; the retry limit prevents a third execution.
    assert len(selfheal_env.execute_calls) == 2
    assert len(selfheal_env.guard_calls) == 2
    assert all(call["passed"] is True for call in selfheal_env.guard_calls)
    assert len(llm.prompts) == 2  # generation + one Reflection; fallback uses no LLM

    with sqlite3.connect(selfheal_env.db_file) as connection:
        assert connection.execute("SELECT COUNT(*) FROM schools").fetchone()[0] == 2
