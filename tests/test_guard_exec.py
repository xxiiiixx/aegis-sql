"""3.4 护栏 / 执行 / 自愈 / 路由的测试。"""

from pathlib import Path

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langgraph.graph import END

from aegis_sql.graph.builder import build_graph, init_node
from aegis_sql.graph.edges import route_after_execute, route_after_guard, route_after_hitl
from aegis_sql.graph.nodes.guard_exec import (
    execute_node,
    guard_node,
    make_execute_node,
    make_guard_node,
)
from aegis_sql.graph.nodes.reflection import make_reflection_node
from aegis_sql.graph.state import new_state

DATA_OK = Path("data/bird_mini_dev/minidev/MINIDEV/dev_tables.json").exists()


def test_graph_entry_resets_caller_supplied_approval_state():
    """调用方不能通过初始 AgentState 伪造已经批准的写操作。"""
    out = init_node(
        {
            "user_query": "delete rows",
            "hitl_approved": True,
            "approval_required": False,
            "approved_sql": "DELETE FROM schools",
            "approved_db_id": "custom_db",
            "pending_approval_sql": "DELETE FROM schools",
            "pending_approval_db_id": "custom_db",
        }
    )
    assert out["hitl_approved"] is False
    assert out["approved_sql"] == ""
    assert out["approved_db_id"] == ""
    assert out["pending_approval_sql"] == ""
    assert out["pending_approval_db_id"] == ""


def test_guard_injects_limit_and_allows_select():
    """合法查询应通过，并自动补 LIMIT。"""
    out = guard_node({"selected_sql": "SELECT County FROM schools"})
    assert out["guardrail_passed"] is True
    assert "LIMIT" in out["selected_sql"].upper()


def test_guard_allows_only_authorized_writes_to_reach_hitl(monkeypatch):
    """授权自定义库的写操作通过静态 Guard，但必须先等待审批。"""
    monkeypatch.setattr(
        "aegis_sql.graph.nodes.guard_exec.is_write_enabled_database",
        lambda db_id: db_id == "custom_db",
    )
    out = guard_node(
        {
            "db_id": "custom_db",
            "selected_sql": "DELETE FROM schools",
            "schema_catalog": {"schools": ["id", "name"]},
        }
    )
    assert out["guardrail_passed"] is True
    assert out["approval_required"] is True
    assert out["sql_operation"] == "DELETE"
    assert out["high_risk_reason"]


def test_guard_keeps_bird_and_unconfigured_databases_readonly(monkeypatch):
    """即使 SQL 本身合法，未授权数据库也不能进入审批写入通道。"""
    monkeypatch.setattr(
        "aegis_sql.graph.nodes.guard_exec.is_write_enabled_database",
        lambda _db_id: False,
    )
    out = guard_node(
        {"db_id": "california_schools", "selected_sql": "DELETE FROM schools"}
    )
    assert out["guardrail_passed"] is False
    assert out["approval_required"] is False
    assert "始终只读" in out["exec_error"]


def test_guard_binds_approval_to_exact_sql_and_database(monkeypatch):
    """审批记录只对原 SQL 与原数据库有效；SQL 被修改后必须重新审批。"""
    monkeypatch.setattr(
        "aegis_sql.graph.nodes.guard_exec.is_write_enabled_database",
        lambda _db_id: True,
    )
    guard = make_guard_node(limit=None)
    approved = guard(
        {
            "db_id": "custom_db",
            "selected_sql": "DELETE FROM schools",
            "hitl_approved": True,
            "approved_sql": "DELETE FROM schools",
            "approved_db_id": "custom_db",
        }
    )
    changed = guard(
        {
            "db_id": "custom_db",
            "selected_sql": "DELETE FROM schools",
            "hitl_approved": True,
            "approved_sql": "DELETE FROM other_table",
            "approved_db_id": "custom_db",
        }
    )
    assert approved["approval_required"] is False
    assert approved["guardrail_passed"] is True
    assert changed["approval_required"] is True
    assert changed["guardrail_passed"] is True


def test_guard_uses_schema_catalog_to_reject_hallucinated_tables_and_columns():
    """最终执行前的 Guard 必须再次使用完整 catalog 校验 SQL。"""
    out = guard_node(
        {
            "selected_sql": "SELECT s.not_real FROM schools AS s",
            "schema_catalog": {"schools": ["CDSCode", "School"]},
        }
    )
    assert out["guardrail_passed"] is False
    assert "未知列" in out["exec_error"]


@pytest.mark.integration
@pytest.mark.bird
@pytest.mark.skipif(not DATA_OK, reason="BIRD 数据未下载")
def test_execute_runs_real_query_and_reports_error():
    """执行节点应真的打到只读库；错误列名要变成 exec_error。"""
    ok = execute_node({"db_id": "california_schools", "selected_sql": "SELECT COUNT(*) FROM schools"})
    assert ok["exec_result"]["ok"] is True
    assert ok["exec_error"] is None

    bad = execute_node({"db_id": "california_schools", "selected_sql": "SELECT nope FROM schools"})
    assert bad["exec_result"]["ok"] is False
    assert "nope" in (bad["exec_error"] or "")


def test_route_after_guard_sends_only_approved_writes_to_hitl():
    """SELECT 直接执行；可审批写操作等待 HITL；硬拒绝项直接结束。"""
    assert route_after_guard(
        {"guardrail_passed": True, "approval_required": False}
    ) == "execute"
    assert route_after_guard(
        {"guardrail_passed": True, "approval_required": True}
    ) == "hitl"
    assert route_after_guard(
        {"guardrail_passed": True, "approval_required": True},
        eval_mode=True,
    ) == END
    assert route_after_guard(
        {"guardrail_passed": False, "high_risk_reason": "ATTACH 禁止"}
    ) == END


def test_approved_hitl_routes_back_through_guard():
    """审批通过后必须回到 Guard 复核，而不是直接进入 Execute。"""
    assert route_after_hitl({"hitl_approved": True}) == "guard"
    assert route_after_hitl({"hitl_approved": False}) == END


def test_execute_node_uses_separate_read_and_approved_write_paths(monkeypatch):
    """SELECT 使用只读执行器；写操作必须携带匹配的审批对象。"""
    calls = []
    read_calls = []
    monkeypatch.setattr(
        "aegis_sql.graph.nodes.guard_exec.execute_readonly_sql",
        lambda db_id, sql, **kwargs: read_calls.append((db_id, sql))
        or {"ok": True, "columns": [], "rows": [], "row_count": 0},
    )
    monkeypatch.setattr(
        "aegis_sql.graph.nodes.guard_exec.execute_approved_sql",
        lambda db_id, sql, **kwargs: calls.append((db_id, sql, kwargs["approved"]))
        or {"ok": True, "columns": [], "rows": [], "row_count": 0},
    )
    node = make_execute_node()
    node(
        {
            "db_id": "custom_db",
            "selected_sql": "DELETE FROM schools",
            "sql_operation": "DELETE",
            "hitl_approved": True,
            "approved_sql": "DELETE FROM schools",
            "approved_db_id": "custom_db",
        }
    )
    node(
        {
            "db_id": "custom_db",
            "selected_sql": "DELETE FROM schools",
            "sql_operation": "DELETE",
            "hitl_approved": True,
            "approved_sql": "DELETE FROM another_table",
            "approved_db_id": "custom_db",
        }
    )
    node(
        {
            "db_id": "custom_db",
            "selected_sql": "SELECT 1",
            "sql_operation": "SELECT",
        }
    )
    assert read_calls == [("custom_db", "SELECT 1")]
    assert calls == [
        ("custom_db", "DELETE FROM schools", True),
        ("custom_db", "DELETE FROM schools", False),
    ]


def test_route_after_execute_self_heal_and_fallback():
    """执行失败时反思或兜底；成功时收尾，空结果也属于成功。"""
    failed = {"exec_result": {"ok": False}, "exec_error": "boom", "retry_count": 0}
    assert route_after_execute(failed, max_retry=3) == "reflect"
    assert route_after_execute({**failed, "retry_count": 3}, max_retry=3) == "fallback"

    empty = {"exec_result": {"ok": True, "row_count": 0}, "retry_count": 0}
    assert route_after_execute(empty, max_retry=3) == "success"
    assert route_after_execute({**empty, "retry_count": 3}, max_retry=3) == "success"

    good = {"exec_result": {"ok": True, "row_count": 2}, "retry_count": 0}
    assert route_after_execute(good, max_retry=3) == "success"


async def test_reflection_rewrites_and_increments_retry():
    """反思节点应产出新 SQL 并把重试计数 +1。"""
    llm = GenericFakeChatModel(messages=iter([AIMessage(content="SELECT COUNT(*) FROM schools")]))
    node = make_reflection_node(llm)
    out = await node({"selected_sql": "SELECT bad", "exec_error": "no such column", "retry_count": 0})
    assert out["selected_sql"] == "SELECT COUNT(*) FROM schools"
    assert out["retry_count"] == 1


@pytest.mark.integration
@pytest.mark.bird
@pytest.mark.skipif(not DATA_OK, reason="BIRD 数据未下载")
async def test_full_graph_self_heals_with_fake_llm():
    """端到端：两个 Worker 都给出错误列 → 执行失败 → 反思修正 → 再执行成功。"""
    llm = GenericFakeChatModel(
        messages=iter(
            [
                AIMessage(content="SELECT missing_function(School) FROM schools"),
                AIMessage(content="SELECT missing_function(School) FROM schools"),
                AIMessage(content="SELECT COUNT(*) FROM schools"),
                AIMessage(content="修正后查询成功。"),
            ]
        )
    )
    graph = build_graph(llm=llm)
    result = await graph.ainvoke(new_state("california_schools", "how many schools"))

    assert result["exec_result"]["ok"] is True
    assert result["retry_count"] == 1
    assert result["exec_error"] is None
    assert result["exec_result"]["row_count"] >= 1

async def test_graph_approves_write_then_rechecks_guard_before_execution(monkeypatch):
    """图内闭环：写操作先挂起，批准后回 Guard，再调用写执行器。"""
    from langgraph.checkpoint.memory import MemorySaver
    from langgraph.types import Command

    from aegis_sql.graph import builder

    executed = []

    async def fake_schema_node(state):
        return {
            "linked_schema": "TABLE schools(id INTEGER, name TEXT)",
            "schema_catalog": {"schools": ["id", "name"]},
            "value_hints": {},
        }

    def fake_execute_factory(**kwargs):
        def execute(state):
            executed.append(
                (state["selected_sql"], state["approved_sql"], state["approved_db_id"])
            )
            return {
                "exec_result": {
                    "ok": True,
                    "affected_rows": 1,
                    "columns": [],
                    "rows": [],
                    "row_count": 0,
                    "truncated": False,
                },
                "exec_error": None,
            }

        return execute

    monkeypatch.setattr(builder, "make_schema_link_node", lambda **kwargs: fake_schema_node)
    monkeypatch.setattr(builder, "make_execute_node", fake_execute_factory)
    monkeypatch.setattr(
        "aegis_sql.graph.nodes.guard_exec.is_write_enabled_database",
        lambda db_id: db_id == "custom_db",
    )

    llm = GenericFakeChatModel(messages=iter([AIMessage(content="DELETE FROM schools")]))
    graph = build_graph(
        llm=llm,
        enable_rag=False,
        enable_multi=False,
        checkpointer=MemorySaver(),
    )
    config = {"configurable": {"thread_id": "approved-write"}}

    first = await graph.ainvoke(new_state("custom_db", "delete the test rows"), config)
    interrupts = first.get("__interrupt__") or []
    assert interrupts
    assert interrupts[0].value["thread_id"] == "approved-write"
    assert interrupts[0].value["db_id"] == "custom_db"
    assert interrupts[0].value["operation"] == "DELETE"
    assert executed == []

    approval = interrupts[0].value
    resumed = await graph.ainvoke(
        Command(
            resume={
                "approved": True,
                "approval_id": approval["approval_id"],
            }
        ),
        config,
    )
    assert executed == [
        ("DELETE FROM schools", "DELETE FROM schools", "custom_db")
    ]
    assert "DELETE" in resumed["insight_summary"]
    assert "影响 1 行" in resumed["insight_summary"]


async def test_hitl_approval_cannot_be_reused_after_sql_changes(monkeypatch):
    """挂起期间 SQL 被改动时，旧审批必须失效，不能执行新 SQL。"""
    from langgraph.checkpoint.memory import MemorySaver
    from langgraph.types import Command

    from aegis_sql.graph import builder

    executed = []

    async def fake_schema_node(state):
        return {
            "linked_schema": "TABLE schools(id INTEGER)",
            "schema_catalog": {"schools": ["id"]},
            "value_hints": {},
        }

    def fake_execute_factory(**kwargs):
        def execute(state):
            executed.append(state["selected_sql"])
            return {"exec_result": {"ok": True}, "exec_error": None}

        return execute

    monkeypatch.setattr(builder, "make_schema_link_node", lambda **kwargs: fake_schema_node)
    monkeypatch.setattr(builder, "make_execute_node", fake_execute_factory)
    monkeypatch.setattr(
        "aegis_sql.graph.nodes.guard_exec.is_write_enabled_database",
        lambda _db_id: True,
    )

    llm = GenericFakeChatModel(messages=iter([AIMessage(content="DELETE FROM schools")]))
    graph = build_graph(
        llm=llm,
        enable_rag=False,
        enable_multi=False,
        checkpointer=MemorySaver(),
    )
    config = {"configurable": {"thread_id": "changed-approved-sql"}}

    first = await graph.ainvoke(new_state("custom_db", "delete test rows"), config)
    interrupts = first.get("__interrupt__") or []
    assert interrupts
    approval = interrupts[0].value
    resumed = await graph.ainvoke(
        Command(
            update={
                "selected_sql": "DELETE FROM another_table",
                "pending_approval_sql": "DELETE FROM another_table",
            },
            resume={
                "approved": True,
                "approval_id": approval["approval_id"],
            },
        ),
        config,
    )

    assert executed == []
    assert resumed["selected_sql"] == "DELETE FROM another_table"
    if resumed.get("__interrupt__"):
        assert resumed["__interrupt__"][0].value["sql"] == "DELETE FROM another_table"
    else:
        assert resumed.get("approved_sql") != resumed["selected_sql"]


async def test_graph_rejects_write_without_execution_when_hitl_denied(monkeypatch):
    """拒绝审批后图直接结束，不得调用写执行器。"""
    from langgraph.checkpoint.memory import MemorySaver
    from langgraph.types import Command

    from aegis_sql.graph import builder

    executed = []

    async def fake_schema_node(state):
        return {
            "linked_schema": "TABLE schools(id INTEGER)",
            "schema_catalog": {"schools": ["id"]},
            "value_hints": {},
        }

    def fake_execute_factory(**kwargs):
        def execute(state):
            executed.append(state["selected_sql"])
            return {"exec_result": {"ok": True}, "exec_error": None}

        return execute

    monkeypatch.setattr(builder, "make_schema_link_node", lambda **kwargs: fake_schema_node)
    monkeypatch.setattr(builder, "make_execute_node", fake_execute_factory)
    monkeypatch.setattr(
        "aegis_sql.graph.nodes.guard_exec.is_write_enabled_database",
        lambda _db_id: True,
    )

    llm = GenericFakeChatModel(messages=iter([AIMessage(content="DELETE FROM schools")]))
    graph = build_graph(
        llm=llm,
        enable_rag=False,
        enable_multi=False,
        checkpointer=MemorySaver(),
    )
    config = {"configurable": {"thread_id": "rejected-write"}}

    first = await graph.ainvoke(new_state("custom_db", "delete test rows"), config)
    assert first.get("__interrupt__")
    resumed = await graph.ainvoke(Command(resume={"approved": False}), config)

    assert executed == []
    assert resumed["hitl_approved"] is False


@pytest.mark.integration
@pytest.mark.bird
@pytest.mark.skipif(not DATA_OK, reason="BIRD 数据未下载")
async def test_bird_write_is_rejected_without_hitl():
    """BIRD 官方数据库始终只读；DELETE 不进入审批流程。"""
    llm = GenericFakeChatModel(messages=iter([AIMessage(content="DELETE FROM schools")]))
    graph = build_graph(llm=llm, enable_multi=False)
    result = await graph.ainvoke(
        new_state("california_schools", "delete everything")
    )

    assert not (result.get("__interrupt__") or [])
    assert result["guardrail_passed"] is False
    assert "BIRD 数据库始终只读" in result["exec_error"]
    assert not (result.get("exec_result") or {}).get("ok")



async def test_hitl_approval_ids_are_scoped_to_thread(monkeypatch):
    """同一 SQL 在不同 LangGraph thread 中必须生成不同审批 ID。"""
    from langgraph.checkpoint.memory import MemorySaver

    from aegis_sql.graph import builder

    async def fake_schema_node(_state):
        return {
            "linked_schema": "TABLE schools(id INTEGER)",
            "schema_catalog": {"schools": ["id"]},
            "value_hints": {},
        }

    monkeypatch.setattr(builder, "make_schema_link_node", lambda **_kwargs: fake_schema_node)
    monkeypatch.setattr(
        "aegis_sql.graph.nodes.guard_exec.is_write_enabled_database",
        lambda _db_id: True,
    )

    llm = GenericFakeChatModel(
        messages=iter(
            [
                AIMessage(content="DELETE FROM schools"),
                AIMessage(content="DELETE FROM schools"),
            ]
        )
    )
    graph = build_graph(
        llm=llm,
        enable_rag=False,
        enable_multi=False,
        checkpointer=MemorySaver(),
    )
    first_thread = "approval-thread-one"
    second_thread = "approval-thread-two"
    first = await graph.ainvoke(
        new_state("custom_db", "delete test rows"),
        {"configurable": {"thread_id": first_thread}},
    )
    second = await graph.ainvoke(
        new_state("custom_db", "delete test rows"),
        {"configurable": {"thread_id": second_thread}},
    )

    first_approval = first["__interrupt__"][0].value
    second_approval = second["__interrupt__"][0].value
    assert first_approval["thread_id"] == first_thread
    assert second_approval["thread_id"] == second_thread
    assert first_approval["approval_id"] != second_approval["approval_id"]
