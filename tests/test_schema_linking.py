"""Schema & Value RAG 子图的测试：渲染格式、子图执行、主图接入。"""

import socket
from pathlib import Path

import pytest

from aegis_sql.graph.builder import build_graph
from aegis_sql.graph.state import new_state
from aegis_sql.graph.subgraphs.schema_linking import (
    build_schema_subgraph,
    make_schema_link_node,
    render_linked_schema,
)

DATA_OK = Path("data/bird_mini_dev/minidev/MINIDEV/dev_tables.json").exists()


async def test_full_schema_mode_does_not_build_rag_subgraph(monkeypatch):
    """G0 全库模式不应额外构造一个不会使用的 RAG 子图。"""

    def unexpected_build(**kwargs):
        raise AssertionError("RAG 子图不应在 use_rag=False 时构造")

    monkeypatch.setattr(
        "aegis_sql.graph.subgraphs.schema_linking.build_schema_subgraph",
        unexpected_build,
    )
    monkeypatch.setattr(
        "aegis_sql.graph.subgraphs.schema_linking.get_database_schema",
        lambda db_id: {
            "db_id": db_id,
            "tables": {
                "schools": {
                    "columns": [{"name": "School", "type": "TEXT"}],
                    "foreign_keys": [],
                }
            },
        },
    )
    node = make_schema_link_node(use_rag=False)
    out = await node({"db_id": "sample_db"})
    assert out["linked_schema"].startswith("-- 可用表结构 --")
    assert out["value_hints"] == {}
    assert out["schema_catalog"] == {"schools": ["School"]}


async def test_rag_linker_keeps_full_catalog_beyond_retrieved_tables(monkeypatch):
    """Prompt 只展示召回表，但 Guard catalog 必须包含未被 RAG 召回的真实表。"""

    class _Retrieval:
        def __init__(self):
            self.value_hints = {}
            self.debug = {"bm25": ["schools"]}

        def table_names(self):
            return ["schools"]

    async def fake_retrieve(*args, **kwargs):
        return _Retrieval()

    monkeypatch.setattr(
        "aegis_sql.graph.subgraphs.schema_linking.retrieve", fake_retrieve
    )
    monkeypatch.setattr(
        "aegis_sql.graph.subgraphs.schema_linking.get_database_schema",
        lambda db_id: {
            "db_id": db_id,
            "tables": {
                "schools": {
                    "columns": [{"name": "School", "type": "TEXT"}],
                    "foreign_keys": [],
                },
                "frpm": {
                    "columns": [{"name": "CDSCode", "type": "TEXT"}],
                    "foreign_keys": [],
                },
            },
        },
    )

    subgraph = build_schema_subgraph(store=None)
    out = await subgraph.ainvoke({"db_id": "sample_db", "question": "schools"})

    assert "TABLE schools(" in out["linked_schema"]
    assert "TABLE frpm(" not in out["linked_schema"]
    assert out["schema_catalog"] == {
        "schools": ["School"],
        "frpm": ["CDSCode"],
    }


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
    text = render_linked_schema(schema, {"frpm.County Name": ["Los Angeles"]})
    assert "TABLE frpm(" in text
    assert "CDSCode TEXT PK" in text
    assert "-- FK: frpm.CDSCode -> schools.CDSCode" in text
    assert "frpm.County Name in ['Los Angeles']" in text


@pytest.mark.integration
@pytest.mark.bird
@pytest.mark.skipif(not DATA_OK, reason="BIRD 数据未下载")
async def test_subgraph_links_schema_offline():
    """无 store 时子图应退化为 BM25，仍能产出 linked_schema 与 debug。"""
    subgraph = build_schema_subgraph(store=None)
    out = await subgraph.ainvoke(
        {"db_id": "california_schools", "question": "SAT excellence rate above 0.3"}
    )
    assert out["tables"]
    assert "TABLE " in out["linked_schema"]
    assert out["debug"]["bm25"]
    assert "schools" in out["schema_catalog"]
    assert out["schema_catalog"]["schools"]


@pytest.mark.integration
@pytest.mark.bird
@pytest.mark.skipif(not DATA_OK, reason="BIRD 数据未下载")
async def test_main_graph_populates_linked_schema():
    """主图跑完应把 linked_schema / value_hints 写回 AgentState。"""
    graph = build_graph()
    result = await graph.ainvoke(
        new_state("california_schools", "schools with SAT excellence rate above 0.3")
    )
    assert result["linked_schema"].startswith("-- 可用表结构 --")
    assert isinstance(result["value_hints"], dict)
    assert "schools" in result["schema_catalog"]
    assert "School" in result["schema_catalog"]["schools"]


@pytest.mark.integration
@pytest.mark.bird
@pytest.mark.postgres
@pytest.mark.pgvector
@pytest.mark.skipif(not DATA_OK, reason="BIRD 数据未下载")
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
