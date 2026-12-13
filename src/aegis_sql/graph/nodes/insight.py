"""结果洞察：把执行结果变成一句人话结论 + 可选的 ECharts 配置。"""

from __future__ import annotations

from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from aegis_sql.graph.state import AgentState

INSIGHT_PROMPT = (
    "你是数据分析师。根据 SQL 结果回答用户问题，用中文给出 2~3 句结论，"
    "必须点到关键数字；不要复述 SQL，不要编造结果里没有的数据。"
    "如果 SQL 执行成功但结果行数为 0，明确说明没有找到符合条件的记录；"
    "不要将空结果描述为执行失败，也不要猜测没有记录的原因。"
)


def build_echarts_option(columns: list[str], rows: list[list[Any]]) -> dict | None:
    """按结果形状生成最小可用的 ECharts 配置。
    输入: columns（列名）, rows（数据行）
    输出: ECharts option 或 None（None 表示前端只展示表格）
    规则:
      ├─ 无数据 / 单值单列 → None（一个数字没必要画图）
      ├─ 两列且行数 ≤ 50 且第二列全为数值 → 柱状图
      └─ 其余 → None，交给表格渲染
    """
    if not columns or not rows:
        return None
    if len(rows) == 1 and len(columns) == 1:
        return None
    if len(columns) == 2 and len(rows) <= 50:
        labels = [str(row[0]) for row in rows]
        values = [row[1] for row in rows]
        if all(isinstance(value, (int, float)) for value in values):
            return {
                "tooltip": {},
                "xAxis": {"type": "category", "data": labels},
                "yAxis": {"type": "value"},
                "series": [{"type": "bar", "data": values}],
            }
    return None


def build_insight_prompt(state: AgentState) -> str:
    """把问题、SQL 与结果摘要拼成总结 Prompt（限制行数与字符，控制 token）。"""
    result = state.get("exec_result") or {}
    columns = result.get("columns") or []
    rows = (result.get("rows") or [])[:20]
    lines = [
        f"用户问题: {state.get('rewritten_query') or state.get('user_query', '')}",
        f"执行 SQL: {state.get('selected_sql')}",
        f"结果列: {columns}",
        f"结果行(最多 20 行): {rows}",
        f"总行数: {result.get('row_count')}",
    ]
    if result.get("ok") is True and result.get("row_count") == 0:
        lines.append("执行状态: 查询成功，但没有找到符合条件的记录。")
    return "\n".join(lines)


def make_insight_node(llm: BaseChatModel):
    """构造洞察节点：LLM 写结论，ECharts 配置由结果形状决定。"""

    async def insight(state: AgentState) -> dict:
        result = state.get("exec_result") or {}
        operation = state.get("sql_operation") or "SELECT"
        if operation != "SELECT":
            affected = result.get("affected_rows")
            detail = f"，影响 {affected} 行" if affected is not None else ""
            return {
                "insight_summary": f"已批准并成功执行 {operation}{detail}。",
                "echarts_option": None,
            }

        response = await llm.ainvoke(
            [SystemMessage(content=INSIGHT_PROMPT), HumanMessage(content=build_insight_prompt(state))]
        )
        return {
            "insight_summary": str(response.content).strip(),
            "echarts_option": build_echarts_option(
                result.get("columns") or [], result.get("rows") or []
            ),
        }

    return insight
