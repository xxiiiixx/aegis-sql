"""多路 SQL 生成与优选：Send 并行派生不同推理策略的 Worker，再由 Selector 选一条。

并行写回靠 AgentState.candidate_sqls 的 operator.add 归约；Selector 只负责打分与挑选。
"""

from __future__ import annotations

import json
import re
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.types import Send

from aegis_sql.config import get_settings
from aegis_sql.graph.state import AgentState, SQLCandidate
from aegis_sql.guardrails.ast_checker import check_sql
from aegis_sql.mcp_server.sqlite_server import execute_readonly_sql
from aegis_sql.sql_results import normalize_rows

SYSTEM_PROMPT = (
    "你是严谨的数据分析师，只能使用给定表结构里的表和列写 SQLite 查询。\n"
    "要求：只输出一条 SQL，不要解释，不要 markdown 代码块以外的文字；"
    "列名里有空格或括号时必须用双引号包裹；不要编造列名。"
)

JUDGE_SYSTEM_PROMPT = (
    "你是 SQL 评审。根据用户问题、业务口径和两个候选的查询结果，判断哪一条更可能正确。\n"
    "按优先级检查：①输出列是否与问题要求一致 ②过滤条件是否覆盖题面限定 "
    "③聚合口径（AVG vs SUM/COUNT、NULL、×100）④行数是否符合题面。\n"
    "只输出 JSON：{\"choice\": \"A\" 或 \"B\", \"reason\": \"一句话\"}"
)

class _DefaultLimit:
    """标记调用者未指定 limit；与显式 None（关闭注入）区分。"""


_DEFAULT_LIMIT = _DefaultLimit()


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


def make_selector(
    limit: int | None | _DefaultLimit = _DEFAULT_LIMIT,
    llm: BaseChatModel | None = None,
):
    """构造 Selector；省略 limit 时使用生产默认值，显式 None 时关闭注入。"""
    sql_limit = get_settings().sql_hard_limit if isinstance(limit, _DefaultLimit) else limit

    async def selector(state: AgentState) -> dict:
        candidates = list(state.get("candidate_sqls") or [])
        checked: list[dict[str, Any]] = []
        for candidate in candidates:
            result = check_sql(
                candidate.get("sql", ""),
                schema=state.get("schema_catalog") or None,
                limit=sql_limit,
            )
            checked.append(
                {
                    **candidate,
                    "valid": result.ok,
                    "error": None if result.ok else result.reason,
                    "sql": result.safe_sql if result.ok else candidate.get("sql", ""),
                }
            )

        valid = [c for c in checked if c["valid"]]
        chosen: dict[str, Any] | None
        if not valid:
            chosen = checked[0] if checked else None
        elif len(valid) == 1 or llm is None:
            chosen = valid[0]
        else:
            chosen = await _pick_with_judge(llm, state, valid[:2])

        return {
            "candidate_sqls": [],  # 不覆盖已有列表（reducer 是 add），仅占位
            "selected_sql": chosen["sql"] if chosen else "",
            "guardrail_passed": bool(valid),
            "high_risk_reason": None if valid else (chosen or {}).get("error"),
        }

    return selector


def _preview(db_id: str, sql: str, max_rows: int = 200) -> dict[str, Any]:
    """预执行候选 SQL，取前若干行用于比较（只读、带超时）。"""
    result = execute_readonly_sql(db_id, sql, timeout_sec=5.0, max_rows=max_rows)
    return {
        "ok": bool(result.get("ok")),
        "rows": result.get("rows") or [],
        "columns": result.get("columns") or [],
        "row_count": result.get("row_count", 0),
    }


def _rows_equal(a: list[list[Any]], b: list[list[Any]]) -> bool:
    """比较两份结果是否等价：浮点四舍五入到 4 位后按多重集合比较。"""
    return normalize_rows(a) == normalize_rows(b)


async def _pick_with_judge(llm: BaseChatModel, state: AgentState, valid: list[dict[str, Any]]) -> dict[str, Any]:
    """两候选都合法时：先比结果，结果一致直接取第一条；不一致才请 LLM 当裁判。"""
    if len(valid) < 2:
        return valid[0]

    previews = [_preview(state["db_id"], c["sql"]) for c in valid[:2]]
    if not all(p["ok"] for p in previews):
        return valid[0]  # 有候选执行不了，无法比较，直接取第一条，不浪费裁判调用
    if _rows_equal(previews[0]["rows"], previews[1]["rows"]):
        return valid[0]  # 结果一致，没必要花钱

    prompt = "\n".join(
        [
            f"问题: {state.get('rewritten_query') or state.get('user_query', '')}",
            f"业务口径: {state.get('evidence') or '(无)'}",
            "",
            "候选 A:",
            f"  SQL: {valid[0]['sql']}",
            f"  结果前 5 行: {previews[0]['rows'][:5]}  共 {previews[0]['row_count']} 行",
            "",
            "候选 B:",
            f"  SQL: {valid[1]['sql']}",
            f"  结果前 5 行: {previews[1]['rows'][:5]}  共 {previews[1]['row_count']} 行",
        ]
    )
    try:
        response = await llm.ainvoke(
            [SystemMessage(content=JUDGE_SYSTEM_PROMPT), HumanMessage(content=prompt)]
        )
        match = re.search(r"\{.*\}", str(response.content), re.DOTALL)
        verdict = json.loads(match.group(0)) if match else {}
        return valid[1] if verdict.get("choice") == "B" else valid[0]
    except Exception:  # noqa: BLE001 - 裁判失败时退回第一条合法候选
        return valid[0]
