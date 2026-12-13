"""3.4 护栏 / 执行 / 自愈 / 路由的测试。"""

from pathlib import Path

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langgraph.graph import END

from aegis_sql.graph.builder import build_graph
from aegis_sql.graph.edges import route_after_execute, route_after_guard
from aegis_sql.graph.nodes.guard_exec import execute_node, guard_node
from aegis_sql.graph.nodes.reflection import make_reflection_node
from aegis_sql.graph.state import new_state

DATA_OK = Path("data/bird_mini_dev/minidev/MINIDEV/dev_tables.json").exists()


def test_guard_injects_limit_and_allows_select():
    """合法查询应通过，并自动补 LIMIT。"""
    out = guard_node({"selected_sql": "SELECT County FROM schools"})
    assert out["guardrail_passed"] is True
    assert "LIMIT" in out["selected_sql"].upper()


def test_guard_blocks_write_and_marks_high_risk():
    """写操作必须被拦下并记录高危原因（供 HITL 使用）。"""
    out = guard_node({"selected_sql": "DELETE FROM schools"})
    assert out["guardrail_passed"] is False
    assert out["high_risk_reason"]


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


@pytest.mark.skipif(not DATA_OK, reason="BIRD 数据未下载")
def test_execute_runs_real_query_and_reports_error():
    """执行节点应真的打到只读库；错误列名要变成 exec_error。"""
    ok = execute_node({"db_id": "california_schools", "selected_sql": "SELECT COUNT(*) FROM schools"})
    assert ok["exec_result"]["ok"] is True
    assert ok["exec_error"] is None

    bad = execute_node({"db_id": "california_schools", "selected_sql": "SELECT nope FROM schools"})
    assert bad["exec_result"]["ok"] is False
    assert "nope" in (bad["exec_error"] or "")


def test_route_after_guard_respects_eval_mode():
    """高危 + 非批跑 → 等审批；高危 + 批跑 → 直接终止（不能卡在 human-in-the-loop）。"""
    risky = {"guardrail_passed": False, "high_risk_reason": "写操作"}
    assert route_after_guard(risky) == "hitl"
    assert route_after_guard(risky, eval_mode=True) == END
    assert route_after_guard({"guardrail_passed": True}) == "execute"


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

@pytest.mark.skipif(not DATA_OK, reason="BIRD 数据未下载")
async def test_hitl_interrupt_and_reject_flow():
    """高危 SQL 应挂起等待审批；拒绝后流程终止且不执行。"""
    from langgraph.checkpoint.memory import MemorySaver
    from langgraph.types import Command

    llm = GenericFakeChatModel(
        messages=iter([AIMessage(content="DELETE FROM schools"), AIMessage(content="DELETE FROM schools")])
    )
    graph = build_graph(llm=llm, checkpointer=MemorySaver())
    config = {"configurable": {"thread_id": "test-hitl"}}

    first = await graph.ainvoke(new_state("california_schools", "delete everything"), config)
    interrupts = first.get("__interrupt__") or []
    assert interrupts, "应触发 interrupt 等待人工审批"
    assert interrupts[0].value["type"] == "approve_sql"

    resumed = await graph.ainvoke(Command(resume={"approved": False}), config)
    assert resumed["hitl_approved"] is False
    assert not (resumed.get("exec_result") or {}).get("ok")
