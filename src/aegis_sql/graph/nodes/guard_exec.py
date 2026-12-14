"""SQL 护栏、只读查询、审批写入与 HITL 节点。

自愈环的硬约束：反思后必须回到 guard 节点，不能绕过护栏直接执行。
"""

from __future__ import annotations

import hashlib
from typing import Any

from langchain_core.runnables import RunnableConfig
from langgraph.types import interrupt

from aegis_sql.config import get_settings
from aegis_sql.graph.state import AgentState
from aegis_sql.guardrails.ast_checker import check_sql
from aegis_sql.mcp_server.sqlite_server import (
    execute_approved_sql,
    execute_readonly_sql,
    is_write_enabled_database,
)


def make_guard_node(limit: int | None = 100):
    """构造护栏节点。
    输入: limit（LIMIT 注入上限；None 表示评测模式不注入）
    输出: 节点函数 -> 安全状态、审批要求、操作类型与待执行 SQL
    """

    def guard(state: AgentState) -> dict:
        sql = state.get("selected_sql") or ""
        db_id = state.get("db_id") or ""
        result = check_sql(
            sql,
            schema=state.get("schema_catalog") or None,
            limit=limit,
            allow_writes=True,
        )
        safe_sql = result.safe_sql or sql
        if not result.ok:
            return {
                "guardrail_passed": False,
                "approval_required": False,
                "selected_sql": safe_sql,
                "sql_operation": result.operation,
                "pending_approval_sql": "",
                "pending_approval_db_id": "",
                "high_risk_reason": result.reason if result.is_high_risk else None,
                "exec_error": result.reason,
            }

        if not result.requires_approval:
            return {
                "guardrail_passed": True,
                "approval_required": False,
                "selected_sql": safe_sql,
                "sql_operation": result.operation,
                "pending_approval_sql": "",
                "pending_approval_db_id": "",
                "high_risk_reason": None,
                "exec_error": None,
            }

        if not is_write_enabled_database(db_id):
            reason = f"数据库 {db_id} 未启用写入权限；BIRD 数据库始终只读"
            return {
                "guardrail_passed": False,
                "approval_required": False,
                "selected_sql": safe_sql,
                "sql_operation": result.operation,
                "pending_approval_sql": "",
                "pending_approval_db_id": "",
                "high_risk_reason": reason,
                "exec_error": reason,
            }

        approved = (
            state.get("hitl_approved") is True
            and state.get("approved_sql") == safe_sql
            and state.get("approved_db_id") == db_id
        )
        return {
            "guardrail_passed": True,
            "approval_required": not approved,
            "selected_sql": safe_sql,
            "sql_operation": result.operation,
            "pending_approval_sql": safe_sql,
            "pending_approval_db_id": db_id,
            "high_risk_reason": None if approved else f"{result.operation} 等待人工审批",
            "exec_error": None,
        }

    return guard


def make_execute_node(max_rows: int = 100, timeout_sec: float = 5.0):
    """构造执行节点：SELECT 只读执行；审批写操作走独立事务通道。
    输入: max_rows（返回行上限；评测时放宽）, timeout_sec
    输出: 节点函数 -> {"exec_result", "exec_error"}
    """

    def execute(state: AgentState) -> dict:
        db_id = state["db_id"]
        sql = state["selected_sql"]
        operation = state.get("sql_operation") or ""
        if operation in {
            "INSERT",
            "UPDATE",
            "DELETE",
            "CREATE TABLE",
            "DROP TABLE",
            "ALTER TABLE",
        }:
            approved = (
                state.get("hitl_approved") is True
                and state.get("approved_sql") == sql
                and state.get("approved_db_id") == db_id
            )
            result = execute_approved_sql(
                db_id,
                sql,
                approved=approved,
                timeout_sec=timeout_sec,
                max_rows=max_rows,
            )
        else:
            result = execute_readonly_sql(
                db_id, sql, timeout_sec=timeout_sec, max_rows=max_rows
            )
        if result.get("ok"):
            return {"exec_result": result, "exec_error": None}
        return {"exec_result": result, "exec_error": result.get("error", "执行失败")}

    return execute


# 生产默认值：注入 LIMIT 100、返回最多 100 行
guard_node = make_guard_node(get_settings().sql_hard_limit)
execute_node = make_execute_node(get_settings().sql_hard_limit)


def hitl_node(state: AgentState, config: RunnableConfig) -> dict:
    """暂停图并审批具体 SQL；审批结果绑定线程、SQL 与数据库。"""
    pending_sql = state.get("pending_approval_sql") or ""
    pending_db_id = state.get("pending_approval_db_id") or ""
    thread_id = str(config.get("configurable", {}).get("thread_id") or "")
    approval_id = hashlib.sha256(
        f"{thread_id}\0{pending_db_id}\0{pending_sql}".encode()
    ).hexdigest()
    decision: Any = interrupt(
        {
            "type": "approve_sql",
            "thread_id": thread_id,
            "approval_id": approval_id,
            "db_id": pending_db_id,
            "sql": pending_sql,
            "operation": state.get("sql_operation"),
            "reason": state.get("high_risk_reason"),
        }
    )
    explicitly_approved = (
        isinstance(decision, dict)
        and decision.get("approved") is True
        and decision.get("approval_id") == approval_id
    )
    # 如果挂起期间 SQL 或 db_id 被修改，旧审批不能授权新的执行对象。
    target_unchanged = (
        pending_sql == state.get("selected_sql")
        and pending_db_id == state.get("db_id")
    )
    approved = explicitly_approved and target_unchanged
    return {
        "hitl_approved": approved,
        "approved_sql": pending_sql if approved else "",
        "approved_db_id": pending_db_id if approved else "",
    }


def fallback_node(state: AgentState) -> dict:
    """重试耗尽后的兜底：保留最后一条 SQL 与错误，给出可读结论占位。"""
    error = state.get("exec_error") or "多次重试仍失败"
    return {"insight_summary": f"未能得到有效结果：{error}", "echarts_option": None}
