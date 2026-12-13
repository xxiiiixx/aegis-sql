"""Schema & Value RAG 子图：问题 → 候选表 → 表结构文本。

子图有自己的 SchemaState，只把 linked_schema / schema_catalog / value_hints 交回主图，避免中间检索噪声进 checkpoint。
"""

from __future__ import annotations

from typing import Any

from langgraph.graph import END, START, StateGraph

from aegis_sql.graph.state import SchemaState
from aegis_sql.mcp_server.sqlite_server import get_database_schema
from aegis_sql.rag.retriever import retrieve


def render_linked_schema(schema: dict[str, Any], value_hints: dict[str, list[str]]) -> str:
    """把选中的表渲染成给模型读的文本（也就是“喂表”的内容）。
    输入: schema（get_database_schema 的返回）, value_hints（{表.列: [真实值]}）
    输出: 一段纯文本：TABLE 定义 + 外键 + 值提示
    步骤:
      ├─ 1. 每个表一行 TABLE 名(列 类型 PK/…)
      ├─ 2. 外键单独一行注释，提示 JOIN 路径
      └─ 3. 值提示最多 3 列、每列 3 个值，避免噪声
    """
    lines = ["-- 可用表结构 --"]
    for name, info in schema.get("tables", {}).items():
        columns = ", ".join(
            f'{col["name"]} {col["type"]}' + (" PK" if col.get("primary_key") else "")
            for col in info["columns"]
        )
        lines.append(f"TABLE {name}({columns})")
        for fk in info.get("foreign_keys", [])[:2]:
            lines.append(f"  -- FK: {fk['from']} -> {fk['to']}")

    if value_hints:
        lines.append("-- 库内真实值提示 --")
        for table_column, values in list(value_hints.items())[:3]:
            lines.append(f"  {table_column} in {values[:3]}")
    return "\n".join(lines)


def build_schema_subgraph(store: Any | None = None, top_k: int = 5):
    """编译 Schema & Value RAG 子图。
    输入: store（可为 None：无向量通道时退化为 BM25）, top_k
    输出: 编译后的子图（输入输出都是 SchemaState）
    步骤:
      ├─ 1. retrieve 节点：调 2.2 混合检索，写 tables / value_hints / debug
      └─ 2. render 节点：按 tables 取 DDL，渲染 linked_schema
    """

    async def node_retrieve(state: SchemaState) -> dict:
        result = await retrieve(
            state["db_id"], state["question"], store=store, top_k=top_k
        )
        return {
            "tables": result.table_names(),
            "value_hints": result.value_hints,
            "debug": result.debug,
        }

    async def node_render(state: SchemaState) -> dict:
        # Prompt 只展示检索命中的相关表；校验目录则始终取整库，避免 RAG 漏召回
        # 某张合法表时，Guard 将其误判为幻觉表。
        full_schema = get_database_schema(state["db_id"])
        selected = set(state.get("tables") or [])
        linked = {
            "tables": {
                name: info
                for name, info in full_schema.get("tables", {}).items()
                if name in selected
            }
        }
        return {
            "linked_schema": render_linked_schema(linked, state.get("value_hints") or {}),
            "schema_catalog": schema_catalog_from_database_schema(full_schema),
        }

    graph = StateGraph(SchemaState)
    graph.add_node("retrieve", node_retrieve)
    graph.add_node("render", node_render)
    graph.add_edge(START, "retrieve")
    graph.add_edge("retrieve", "render")
    graph.add_edge("render", END)
    return graph.compile()


def schema_catalog_from_database_schema(schema: dict[str, Any]) -> dict[str, list[str]]:
    """把 SQLite 元数据转成 checkpoint 友好的完整 catalog（表名 -> 列名列表）。"""
    return {
        table: [column["name"] for column in info.get("columns", [])]
        for table, info in schema.get("tables", {}).items()
    }


def full_schema_text(db_id: str) -> str:
    """不做检索时的基线：把整库所有表结构直接渲染出来（G0 用）。"""
    schema = get_database_schema(db_id)
    return render_linked_schema(schema, {})


def make_schema_link_node(store: Any | None = None, top_k: int = 5, use_rag: bool = True):
    """给主图用的节点：跑一次子图，只把结果写回主图状态。
    use_rag=False 时退化为“全库 DDL 直塞”（消融实验的 G0 基线）。
    """

    if not use_rag:

        async def schema_link_full(state: dict) -> dict:
            schema = get_database_schema(state["db_id"])
            return {
                "linked_schema": render_linked_schema(schema, {}),
                "schema_catalog": schema_catalog_from_database_schema(schema),
                "value_hints": {},
            }

        return schema_link_full

    subgraph = build_schema_subgraph(store=store, top_k=top_k)

    async def schema_link(state: dict) -> dict:
        out = await subgraph.ainvoke(
            {"db_id": state["db_id"], "question": state.get("rewritten_query") or state["user_query"]}
        )
        return {
            "linked_schema": out.get("linked_schema", ""),
            "schema_catalog": out.get("schema_catalog", {}),
            "value_hints": out.get("value_hints", {}),
        }

    return schema_link
