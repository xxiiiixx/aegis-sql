"""护栏、只读执行与 HITL 审批节点。

自愈环的硬约束：反思后必须回到 guard 节点，不能绕过护栏直接执行。
"""

from __future__ import annotations

from typing import Any

from langgraph.types import interrupt

from aegis_sql.config import get_settings
from aegis_sql.graph.state import AgentState
from aegis_sql.guardrails.ast_checker import check_sql
from aegis_sql.mcp_server.sqlite_server import execute_readonly_sql


def make_guard_node(limit: int | None = 100):
    """构造护栏节点。
    输入: limit（LIMIT 注入上限；None 表示评测模式不注入）
    输出: 节点函数 -> {"guardrail_passed", "selected_sql", "high_risk_reason", "exec_error"}
    """

    def guard(state: AgentState) -> dict:
        sql = state.get("selected_sql") or ""
        result = check_sql(sql, schema=state.get("schema_catalog") or None, limit=limit)
        return {
            "guardrail_passed": result.ok,
            "selected_sql": result.safe_sql or sql,
            "high_risk_reason": None if result.ok else (result.reason if result.is_high_risk else None),
            "exec_error": None if result.ok else result.reason,
        }

    return guard


def make_execute_node(max_rows: int = 100, timeout_sec: float = 5.0):
    """构造执行节点：只读执行 + 超时强杀。
    输入: max_rows（返回行上限；评测时放宽）, timeout_sec
    输出: 节点函数 -> {"exec_result", "exec_error"}
    """

    def execute(state: AgentState) -> dict:
        result = execute_readonly_sql(
            state["db_id"], state["selected_sql"], timeout_sec=timeout_sec, max_rows=max_rows
        )
        if result.get("ok"):
            return {"exec_result": result, "exec_error": None}
        return {"exec_result": result, "exec_error": result.get("error", "执行失败")}

    return execute


# 生产默认值：注入 LIMIT 100、返回最多 100 行
guard_node = make_guard_node(get_settings().sql_hard_limit)
execute_node = make_execute_node(get_settings().sql_hard_limit)


def hitl_node(state: AgentState) -> dict:
    """高危 SQL 的人工审批：挂起图，等待前端 resume。"""
    decision: Any = interrupt(
        {
            "type": "approve_sql",
            "sql": state.get("selected_sql"),
            "reason": state.get("high_risk_reason"),
        }
    )
    approved = bool(decision.get("approved")) if isinstance(decision, dict) else bool(decision)
    return {"hitl_approved": approved}


def fallback_node(state: AgentState) -> dict:
    """重试耗尽后的兜底：保留最后一条 SQL 与错误，给出可读结论占位。"""
    error = state.get("exec_error") or "多次重试仍失败"
    return {"insight_summary": f"未能得到有效结果：{error}", "echarts_option": None}
