"""条件路由：执行结果决定是自愈、兜底还是继续。

所有“重新生成”都只能回到 guard，绝不能直接回 execute —— 否则护栏形同虚设。
"""

from __future__ import annotations

from langgraph.graph import END

from aegis_sql.config import get_settings
from aegis_sql.graph.state import AgentState


def route_after_guard(state: AgentState, *, eval_mode: bool = False) -> str:
    """Guard 通过后：只读 SQL 直接执行，写操作等待审批；批跑禁止写入。"""
    if not state.get("guardrail_passed"):
        return END
    if state.get("approval_required"):
        return END if eval_mode else "hitl"
    return "execute"


def route_after_hitl(state: AgentState) -> str:
    """审批通过后回到 Guard 复核 SQL 与数据库绑定；拒绝或审批标识不匹配则结束。"""
    return "guard" if state.get("hitl_approved") is True else END


def route_after_execute(state: AgentState, *, max_retry: int | None = None) -> str:
    """执行之后的去向：成功收尾；可重试则反思；否则兜底。
    判断依据:
      ├─ ok 且无执行错误 → success（允许零行结果）
      ├─ 执行失败且 retry_count < max_retry → reflect
      └─ 其余 → fallback
    """
    limit = max_retry if max_retry is not None else get_settings().max_retry
    result = state.get("exec_result") or {}
    failed = bool(state.get("exec_error")) or result.get("ok") is not True

    if not failed:
        return "success"
    if (state.get("retry_count") or 0) < limit:
        return "reflect"
    return "fallback"
