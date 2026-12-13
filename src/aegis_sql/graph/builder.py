"""主图编译工厂：组装 Schema RAG、SQL 生成、安全执行与结果洞察流程。"""

from __future__ import annotations

from typing import Any

from langchain_core.messages import HumanMessage
from langgraph.graph import END, START, StateGraph

from aegis_sql.config import get_settings
from aegis_sql.graph.edges import route_after_execute, route_after_guard, route_after_hitl
from aegis_sql.graph.nodes.generators import (
    STRATEGIES,
    fanout_sql_workers,
    make_selector,
    make_sql_worker,
)
from aegis_sql.graph.nodes.guard_exec import (
    fallback_node,
    hitl_node,
    make_execute_node,
    make_guard_node,
)
from aegis_sql.graph.nodes.insight import make_insight_node
from aegis_sql.graph.nodes.reflection import make_reflection_node
from aegis_sql.graph.state import AgentState
from aegis_sql.graph.subgraphs.schema_linking import make_schema_link_node


def init_node(state: AgentState) -> dict[str, Any]:
    """入口节点：把用户原话规整进 rewritten_query，并记入对话历史。
    输入: AgentState（至少含 user_query）
    输出: {"rewritten_query", "messages"}
    """
    query = (state.get("user_query") or "").strip()
    return {
        "rewritten_query": query,
        "messages": [HumanMessage(content=query)],
        # 外部输入不能伪造审批状态；只有本次图内 interrupt 恢复才能写入审批绑定。
        "approval_required": False,
        "hitl_approved": False,
        "pending_approval_sql": "",
        "pending_approval_db_id": "",
        "approved_sql": "",
        "approved_db_id": "",
        "sql_operation": "",
    }


def build_graph(
    checkpointer: Any | None = None,
    store: Any | None = None,
    *,
    llm: Any | None = None,
    eval_mode: bool = False,
    enable_rag: bool = True,
    enable_multi: bool = True,
    enable_selfheal: bool = True,
):
    """编译主图。
    输入: checkpointer（断点存储）, store（长期记忆）, llm（可选模型）, eval_mode（批跑模式）
    输出: 编译后的图
    步骤:
      ├─ 1. 建立 StateGraph 并挂载入口与 Schema RAG
      ├─ 2. 有模型时加入并行 SQL 生成、Selector、护栏、HITL、执行与自愈
      ├─ 3. 执行成功后生成洞察；失败且耗尽重试时走兜底
      └─ 4. 用传入的 checkpointer/store 编译
    """
    graph = StateGraph(AgentState)
    graph.add_node("init", init_node)
    graph.add_node("schema_link", make_schema_link_node(store=store, use_rag=enable_rag))
    graph.add_edge(START, "init")
    graph.add_edge("init", "schema_link")

    if llm is not None:
        # 3.3：Send 并行派生多个 SQL Worker，再由 Selector 选优
        graph.add_node("sql_worker", make_sql_worker(llm))
        settings = get_settings()
        graph.add_node(
            "selector",
            make_selector(
                limit=None if eval_mode else settings.sql_hard_limit,
                llm=llm if enable_multi else None,
            ),
        )
        strategies = list(STRATEGIES) if enable_multi else ["decompose"]
        graph.add_conditional_edges(
            "schema_link", lambda state: fanout_sql_workers(state, strategies), ["sql_worker"]
        )
        graph.add_edge("sql_worker", "selector")

        # 3.4：护栏 → （审批）→ 执行 → 自愈 / 兜底
        # 评测模式：不注入 LIMIT、放宽返回行数，保证与金标 SQL 可比
        graph.add_node("guard", make_guard_node(None if eval_mode else settings.sql_hard_limit))
        graph.add_node("hitl", hitl_node)
        graph.add_node(
            "execute",
            make_execute_node(max_rows=10000 if eval_mode else settings.sql_hard_limit),
        )
        graph.add_node("reflect", make_reflection_node(llm))
        graph.add_node("fallback", fallback_node)
        graph.add_node("insight", make_insight_node(llm))

        graph.add_edge("selector", "guard")
        graph.add_conditional_edges(
            "guard",
            lambda state: route_after_guard(state, eval_mode=eval_mode),
            ["execute", "hitl", END],
        )
        graph.add_conditional_edges("hitl", route_after_hitl, ["guard", END])
        graph.add_conditional_edges(
            "execute",
            lambda state: route_after_execute(state, max_retry=None if enable_selfheal else 0),
            {"reflect": "reflect", "fallback": "fallback", "success": "insight"},
        )
        # 硬约束：反思之后必须回到 guard，不能直接执行
        graph.add_edge("reflect", "guard")
        graph.add_edge("fallback", END)
        graph.add_edge("insight", END)
    else:
        # 未配置模型时图只做检索与喂表，便于离线测试
        graph.add_edge("schema_link", END)

    # 批跑模式不允许写操作；交互模式的审批恢复后必须重新经过 Guard。
    return graph.compile(checkpointer=checkpointer, store=store)
