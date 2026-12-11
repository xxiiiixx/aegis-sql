"""Schema & Value RAG 子图的测试：渲染格式、子图执行、主图接入。"""

import socket

import pytest

from aegis_sql.graph.builder import build_graph
from aegis_sql.graph.state import new_state
from aegis_sql.graph.subgraphs.schema_linking import build_schema_subgraph, render_linked_schema

pytestmark = pytest.mark.skipif(
    not __import__("pathlib").Path("data/bird_mini_dev/minidev/MINIDEV/dev_tables.json").exists(),
    reason="BIRD 数据未下载",
)


def _pg_up() -> bool:
    try:
        with socket.create_connection(("127.0.0.1", 5432), timeout=1):
            return True
    except OSError:
        return False


def test_render_contains_table_fk_and_hints():
    """渲染应包含表定义、PK 标记、外键与值提示。"""
    schema = {
        "tables": {
            "frpm": {
                "columns": [
                    {"name": "CDSCode", "type": "TEXT", "primary_key": True},
                    {"name": "County Name", "type": "TEXT", "primary_key": False},
                ],
                "foreign_keys": [{"from": "frpm.CDSCode", "to": "schools.CDSCode"}],
            }
        }
    }
    text = render_linked_schema(schema, {"County Name": ["Los Angeles"]})
    assert "TABLE frpm(" in text
    assert "CDSCode TEXT PK" in text
    assert "-- FK: frpm.CDSCode -> schools.CDSCode" in text
    assert "Los Angeles" in text


async def test_subgraph_links_schema_offline():
    """无 store 时子图应退化为 BM25，仍能产出 linked_schema 与 debug。"""
    subgraph = build_schema_subgraph(store=None)
    out = await subgraph.ainvoke(
        {"db_id": "california_schools", "question": "SAT excellence rate above 0.3"}
    )
    assert out["tables"]
    assert "TABLE " in out["linked_schema"]
    assert out["debug"]["bm25"]


async def test_main_graph_populates_linked_schema():
    """主图跑完应把 linked_schema / value_hints 写回 AgentState。"""
    graph = build_graph()
    result = await graph.ainvoke(
        new_state("california_schools", "schools with SAT excellence rate above 0.3")
    )
    assert result["linked_schema"].startswith("-- 可用表结构 --")
    assert isinstance(result["value_hints"], dict)


@pytest.mark.skipif(not _pg_up(), reason="本地 PostgreSQL 未启动")
async def test_subgraph_uses_vector_when_store_present():
    """有 store 时子图 debug 里应同时出现 bm25 与 vector 两路。"""
    from aegis_sql.memory import open_memory
    from aegis_sql.rag.vector import build_vector_index

    async with open_memory() as mem:
        await build_vector_index("california_schools", mem.store, namespace="test_schema")
        subgraph = build_schema_subgraph(store=mem.store)
        out = await subgraph.ainvoke(
            {"db_id": "california_schools", "question": "students with high SAT scores"}
        )
    assert out["debug"]["vector"]
    assert "satscores" in out["tables"]
