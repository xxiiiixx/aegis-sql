"""3.5 洞察节点与 ECharts 配置的测试。"""

from pathlib import Path

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from aegis_sql.graph.builder import build_graph
from aegis_sql.graph.nodes.insight import (
    build_echarts_option,
    build_insight_prompt,
    make_insight_node,
)
from aegis_sql.graph.state import new_state

DATA_OK = Path("data/bird_mini_dev/minidev/MINIDEV/dev_tables.json").exists()


def test_echarts_bar_for_two_columns():
    """两列（标签 + 数值）且行数不大时应生成柱状图。"""
    option = build_echarts_option(["School", "count"], [["A", 3], ["B", 5]])
    assert option is not None
    assert option["series"][0]["type"] == "bar"
    assert option["xAxis"]["data"] == ["A", "B"]


def test_echarts_none_for_single_value_or_text():
    """单个数字没必要画图；非数值列也不画。"""
    assert build_echarts_option(["n"], [[42]]) is None
    assert build_echarts_option(["a", "b"], [["x", "y"], ["z", "w"]]) is None
    assert build_echarts_option([], []) is None


def test_empty_result_prompt_explains_successful_empty_result():
    """成功但零行时，应明确告诉 Insight 这是没有匹配记录，而非执行失败。"""
    prompt = build_insight_prompt(
        {
            "rewritten_query": "find schools in an unknown county",
            "selected_sql": "SELECT School FROM schools WHERE County = 'unknown'",
            "exec_result": {
                "ok": True,
                "columns": ["School"],
                "rows": [],
                "row_count": 0,
            },
        }
    )
    assert "查询成功，但没有找到符合条件的记录" in prompt


async def test_insight_node_writes_summary_and_chart():
    """洞察节点应写入自然语言结论，并按结果形状附带图表配置。"""
    llm = GenericFakeChatModel(messages=iter([AIMessage(content="洛杉矶县共有 3 所学校。")]))
    node = make_insight_node(llm)
    out = await node(
        {
            "rewritten_query": "how many schools in LA",
            "selected_sql": "SELECT School, count FROM t",
            "exec_result": {"columns": ["School", "count"], "rows": [["A", 3]], "row_count": 1},
        }
    )
    assert out["insight_summary"] == "洛杉矶县共有 3 所学校。"
    assert out["echarts_option"] is not None


@pytest.mark.integration
@pytest.mark.bird
@pytest.mark.skipif(not DATA_OK, reason="BIRD 数据未下载")
async def test_full_graph_ends_with_insight():
    """整图跑完后应带上 insight_summary（三处模型调用：两个 Worker + 一次总结）。"""
    llm = GenericFakeChatModel(
        messages=iter(
            [
                AIMessage(content="SELECT COUNT(*) FROM schools"),
                AIMessage(content="SELECT COUNT(*) FROM schools"),
                AIMessage(content="该校库中共有若干所学校。"),
            ]
        )
    )
    graph = build_graph(llm=llm)
    result = await graph.ainvoke(new_state("california_schools", "how many schools"))
    assert result["exec_result"]["ok"] is True
    assert result["insight_summary"] == "该校库中共有若干所学校。"
