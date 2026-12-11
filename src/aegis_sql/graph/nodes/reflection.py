"""反思节点：把执行错误与表结构回灌给模型，重写一条 SQL。"""

from __future__ import annotations

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from aegis_sql.graph.nodes.generators import SYSTEM_PROMPT, extract_sql
from aegis_sql.graph.state import AgentState


def build_reflection_prompt(state: AgentState) -> str:
    """拼反思 Prompt：原 SQL + 错误 + 表结构 + 原问题。"""
    return "\n".join(
        [
            "上一条 SQL 执行失败或返回空结果，请修正。",
            f"数据库: {state.get('db_id')}",
            state.get("linked_schema", ""),
            "-- 业务口径 --" if (state.get("evidence") or "").strip() else "",
            (state.get("evidence") or "").strip(),
            f"原 SQL: {state.get('selected_sql')}",
            f"错误信息: {state.get('exec_error')}",
            f"原问题: {state.get('rewritten_query') or state.get('user_query', '')}",
            "只输出修正后的 SQL。",
        ]
    )


def make_reflection_node(llm: BaseChatModel):
    """构造反思节点：重写 SQL 并把重试计数 +1。"""

    async def reflect(state: AgentState) -> dict:
        response = await llm.ainvoke(
            [SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=build_reflection_prompt(state))]
        )
        return {
            "selected_sql": extract_sql(str(response.content)),
            "retry_count": (state.get("retry_count") or 0) + 1,
            "exec_error": None,
        }

    return reflect
