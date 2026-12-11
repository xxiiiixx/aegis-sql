"""条件路由：执行结果决定是自愈、兜底还是继续。

所有“重新生成”都只能回到 guard，绝不能直接回 execute —— 否则护栏形同虚设。
"""

from __future__ import annotations

from langgraph.graph import END

from aegis_sql.config import get_settings
from aegis_sql.graph.state import AgentState


def route_after_guard(state: AgentState, *, eval_mode: bool = False) -> str:
    """护栏之后的去向：通过则执行；高危且非批跑则等人工审批；其余直接终止。"""
    if state.get("guardrail_passed"):
        return "execute"
    if state.get("high_risk_reason") and not eval_mode:
        return "hitl"
    return END


def route_after_hitl(state: AgentState) -> str:
    """人工审批之后的去向：批准才执行。"""
    return "execute" if state.get("hitl_approved") else END


def route_after_execute(state: AgentState, *, max_retry: int | None = None) -> str:
    """执行之后的去向：成功收尾；可重试则反思；否则兜底。
    判断依据:
      ├─ ok 且非空集 → success
      ├─ 报错或空集且 retry_count < max_retry → reflect
      └─ 其余 → fallback
    """
    limit = max_retry if max_retry is not None else get_settings().max_retry
    result = state.get("exec_result") or {}
    failed = bool(state.get("exec_error")) or not result.get("ok") or result.get("row_count", 0) == 0

    if not failed:
        return "success"
    if (state.get("retry_count") or 0) < limit:
        return "reflect"
    return "fallback"
