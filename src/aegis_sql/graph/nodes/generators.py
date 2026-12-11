"""多路 SQL 生成与优选：Send 并行派生不同推理策略的 Worker，再由 Selector 选一条。

并行写回靠 AgentState.candidate_sqls 的 operator.add 归约；Selector 只负责打分与挑选。
"""

from __future__ import annotations

import re
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.types import Send

from aegis_sql.config import get_settings
from aegis_sql.graph.state import AgentState, SQLCandidate
from aegis_sql.guardrails.ast_checker import check_sql

SYSTEM_PROMPT = (
    "你是严谨的数据分析师，只能使用给定表结构里的表和列写 SQLite 查询。\n"
    "要求：只输出一条 SQL，不要解释，不要 markdown 代码块以外的文字；"
    "列名里有空格或括号时必须用双引号包裹；不要编造列名。"
)

STRATEGIES: dict[str, str] = {
    "decompose": "先把问题拆成子问题，再逐步组合成一条 SQL。",
    "execution_plan": "先想清楚过滤条件与聚合层级（WHERE → GROUP BY → HAVING → ORDER BY），再写 SQL。",
}


def extract_sql(text: str) -> str:
    """从模型回复里抠出 SQL：优先取代码块，否则取第一条语句。
    输入: 模型原始回复
    输出: 去掉围栏与多余空白的 SQL 文本
    """
    fence = chr(96) * 3  # 三个反引号，避免源码里出现难读的转义
    fenced = re.search(rf"{fence}(?:sql)?\s*(.+?){fence}", text, re.DOTALL | re.IGNORECASE)
    sql = fenced.group(1) if fenced else text
    return sql.strip().rstrip(";").strip()


def build_worker_prompt(state: dict[str, Any], strategy: str) -> str:
    """把表结构、值提示、问题与策略拼成 Worker 的输入。"""
    hints = state.get("value_hints") or {}
    hint_lines = [f"- {col}: {values[:3]}" for col, values in list(hints.items())[:5]]
    evidence = (state.get("evidence") or "").strip()
    return "\n".join(
        [
            f"数据库: {state['db_id']}",
            state.get("linked_schema", ""),
            "库内真实值提示:" if hint_lines else "",
            *hint_lines,
            "-- 业务口径 --" if evidence else "",
            evidence,
            "",
            f"问题: {state.get('rewritten_query') or state.get('user_query', '')}",
            "",
            f"生成策略: {STRATEGIES.get(strategy, strategy)}",
        ]
    )


def make_sql_worker(llm: BaseChatModel):
    """构造一个 SQL Worker 节点（每个 Send 带不同 strategy）。"""

    async def sql_worker(state: dict[str, Any]) -> dict:
        strategy = state.get("strategy", "decompose")
        prompt = build_worker_prompt(state, strategy)
        response = await llm.ainvoke(
            [SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=prompt)]
        )
        sql = extract_sql(str(response.content))
        candidate: SQLCandidate = {
            "strategy": strategy,
            "sql": sql,
            "rationale": str(response.content)[:200],
            "valid": False,
        }
        return {"candidate_sqls": [candidate]}

    return sql_worker


def fanout_sql_workers(state: AgentState, strategies: list[str] | None = None) -> list[Send]:
    """条件边：按策略列表派生 Worker；传单元素列表即退化为单路（消融用）。"""
    chosen = strategies or list(STRATEGIES)
    return [
        Send(
            "sql_worker",
            {
                "strategy": strategy,
                "db_id": state["db_id"],
                "rewritten_query": state.get("rewritten_query") or state.get("user_query", ""),
                "linked_schema": state.get("linked_schema", ""),
                "value_hints": state.get("value_hints", {}),
                "evidence": state.get("evidence", ""),
            },
        )
        for strategy in chosen
    ]


def make_selector(limit: int | None = None):
    """构造 Selector 节点：先用护栏过滤，再按“合法优先”挑选。"""
    sql_limit = limit or get_settings().sql_hard_limit

    async def selector(state: AgentState) -> dict:
        candidates = list(state.get("candidate_sqls") or [])
        checked: list[dict[str, Any]] = []
        for candidate in candidates:
            result = check_sql(candidate.get("sql", ""), limit=sql_limit)
            checked.append(
                {
                    **candidate,
                    "valid": result.ok,
                    "error": None if result.ok else result.reason,
                    "sql": result.safe_sql if result.ok else candidate.get("sql", ""),
                }
            )

        valid = [c for c in checked if c["valid"]]
        chosen = valid[0] if valid else (checked[0] if checked else None)
        return {
            "candidate_sqls": [],  # 不覆盖已有列表（reducer 是 add），仅占位
            "selected_sql": chosen["sql"] if chosen else "",
            "guardrail_passed": bool(valid),
            "high_risk_reason": None if valid else (chosen or {}).get("error"),
        }

    return selector
