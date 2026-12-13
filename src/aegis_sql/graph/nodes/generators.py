"""多路 SQL 生成与优选：Send 并行派生不同推理策略的 Worker，再由 Selector 选一条。

并行写回靠 AgentState.candidate_sqls 的 operator.add 归约；Selector 只负责打分与挑选。
"""

from __future__ import annotations

import json
import re
from typing import Any

import sqlglot
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.types import Send
from sqlglot.errors import ParseError

from aegis_sql.config import get_settings
from aegis_sql.graph.state import AgentState, SQLCandidate
from aegis_sql.guardrails.ast_checker import check_sql
from aegis_sql.mcp_server.sqlite_server import execute_readonly_sql
from aegis_sql.sql_results import normalize_rows, normalize_value

SYSTEM_PROMPT = (
    "你是严谨的 SQLite SQL 助手，必须按用户明确意图生成一条 SQL。引用现有数据时只能使用给定 schema "
    "中的表和列；用户明确要求创建表时可以定义新表结构。\n"
    "普通数据查询使用 SELECT；只有用户明确要求修改数据或表结构时，才可生成 INSERT / UPDATE / DELETE "
    "或 CREATE TABLE / DROP TABLE / ALTER TABLE。写操作会暂停等待人工审批，不能为了回答分析问题擅自写入。"
    "严禁生成 ATTACH / DETACH / PRAGMA / load_extension 或多条 SQL。"
    "只输出一条 SQL，不要解释，不要 markdown 代码块以外的文字；"
    "列名里有空格或括号时必须用双引号包裹；不要编造列名。"
)

JUDGE_SYSTEM_PROMPT = (
    "你是 SQL 评审。根据用户问题、业务口径和两个候选的 SQL 与执行预览，判断哪一条更可能正确。\n"
    "按优先级检查：①输出列是否与问题要求一致 ②过滤条件是否覆盖题面限定 "
    "③聚合口径（AVG vs SUM/COUNT、NULL、×100）④行数与排序是否符合题面。\n"
    "注意：预览可能截断或执行失败。必须读取执行状态、列结构和截断标记；"
    "预览不完整或元数据未知时，不能把两条 SQL 认定为等价，应结合 SQL 逻辑选择更可能正确且可执行的一条。\n"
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
    hint_lines = [
        f"- {table_column}: {values[:3]}"
        for table_column, values in list(hints.items())[:5]
    ]
    evidence = (state.get("evidence") or "").strip()
    return "\n".join(
        [
            f"数据库: {state['db_id']}",
            state.get("linked_schema", ""),
            "库内真实值提示（table.column 表示所属表和列）:" if hint_lines else "",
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
                allow_writes=True,
            )
            checked.append(
                {
                    **candidate,
                    "valid": result.ok,
                    "error": None if result.ok else result.reason,
                    "requires_approval": result.requires_approval,
                    "operation": result.operation,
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
            "approval_required": bool(chosen and chosen.get("requires_approval")),
            "sql_operation": (chosen or {}).get("operation", ""),
            "high_risk_reason": None if valid else (chosen or {}).get("error"),
        }

    return selector


def _preview(db_id: str, sql: str, max_rows: int = 200) -> dict[str, Any]:
    """预执行候选 SQL，保留完整性元数据供 Selector 判断是否可比较。"""
    try:
        checked = check_sql(sql, limit=None, allow_writes=True)
        if checked.requires_approval:
            return {
                "ok": False,
                "rows": None,
                "columns": None,
                "row_count": None,
                "truncated": None,
                "error": "写操作等待人工审批，Selector 不执行写操作预览",
            }
        result = execute_readonly_sql(db_id, sql, timeout_sec=5.0, max_rows=max_rows)
    except Exception as exc:  # noqa: BLE001 - 预览失败应交给 Judge，而不是中断 Selector
        return {
            "ok": False,
            "rows": None,
            "columns": None,
            "row_count": None,
            "truncated": None,
            "error": f"{type(exc).__name__}: {exc}",
        }
    return {
        "ok": bool(result.get("ok")),
        "rows": result.get("rows"),
        "columns": result.get("columns"),
        "row_count": result.get("row_count"),
        "truncated": result.get("truncated"),
        "error": result.get("error"),
    }


def _has_explicit_order_by(sql: str) -> bool | None:
    """读取最外层查询的 ORDER BY；无法解析时返回 None，禁止乐观跳过 Judge。"""
    try:
        expression = sqlglot.parse_one(sql, read="sqlite")
    except ParseError:
        return None
    if expression is None:
        return None
    return expression.args.get("order") is not None


def _rows_equal(
    a: list[list[Any]], b: list[list[Any]], *, preserve_order: bool = False
) -> bool:
    """比较行数据；有显式 ORDER BY 时保留顺序，否则按多重集合比较。"""
    if preserve_order:
        normalized_a = [[normalize_value(value) for value in row] for row in a]
        normalized_b = [[normalize_value(value) for value in row] for row in b]
        return normalized_a == normalized_b
    return normalize_rows(a) == normalize_rows(b)


def _previews_prove_equal(
    sql_a: str, sql_b: str, preview_a: dict[str, Any], preview_b: dict[str, Any]
) -> bool:
    """只有两份完整且结构一致的结果才能证明候选 SQL 等价。"""
    previews = (preview_a, preview_b)
    if any(
        preview.get("ok") is not True or preview.get("truncated") is not False
        for preview in previews
    ):
        return False

    if not isinstance(preview_a.get("columns"), list) or not isinstance(
        preview_b.get("columns"), list
    ):
        return False
    if preview_a["columns"] != preview_b["columns"]:
        return False

    for preview in previews:
        rows = preview.get("rows")
        row_count = preview.get("row_count")
        if not isinstance(rows, list) or type(row_count) is not int:
            return False
        if row_count != len(rows):
            return False

    if preview_a["row_count"] != preview_b["row_count"]:
        return False

    ordered_a = _has_explicit_order_by(sql_a)
    ordered_b = _has_explicit_order_by(sql_b)
    if ordered_a is None or ordered_b is None or ordered_a != ordered_b:
        return False

    return _rows_equal(
        preview_a["rows"], preview_b["rows"], preserve_order=ordered_a
    )


def _preview_prompt(label: str, preview: dict[str, Any]) -> str:
    """把执行状态和预览边界明确告知 Judge，避免把截断数据误当完整结果。"""
    ok = preview.get("ok") is True
    truncated = preview.get("truncated")
    truncated_label = "是" if truncated is True else "否" if truncated is False else "未知"
    columns = preview.get("columns")
    row_count = preview.get("row_count")
    rows = preview.get("rows") or []
    error = preview.get("error") or "无"
    return "\n".join(
        [
            f"候选 {label}:",
            f"  执行成功: {'是' if ok else '否'}",
            f"  输出列（含顺序）: {columns if columns is not None else '未知'}",
            f"  已返回行数: {row_count if row_count is not None else '未知'}",
            f"  结果是否截断: {truncated_label}",
            f"  结果前 5 行: {rows[:5]}",
            f"  执行错误: {error}",
        ]
    )


async def _pick_with_judge(llm: BaseChatModel, state: AgentState, valid: list[dict[str, Any]]) -> dict[str, Any]:
    """两候选都合法时：仅在完整结果可证明一致时跳过 LLM Judge。"""
    if len(valid) < 2:
        return valid[0]

    previews = [_preview(state["db_id"], c["sql"]) for c in valid[:2]]
    if _previews_prove_equal(
        valid[0]["sql"], valid[1]["sql"], previews[0], previews[1]
    ):
        return valid[0]  # 完整结果、列结构与排序语义均一致，没必要花钱

    prompt = "\n".join(
        [
            f"问题: {state.get('rewritten_query') or state.get('user_query', '')}",
            f"业务口径: {state.get('evidence') or '(无)'}",
            "",
            f"候选 A SQL: {valid[0]['sql']}",
            _preview_prompt("A", previews[0]),
            "",
            f"候选 B SQL: {valid[1]['sql']}",
            _preview_prompt("B", previews[1]),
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
