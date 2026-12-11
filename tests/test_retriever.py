"""混合检索器的测试：外键扩展 / 词提取 / 两路融合 / 无向量降级。"""

import socket

import pytest

from aegis_sql.rag.retriever import expand_foreign_keys, extract_terms, retrieve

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


def test_expand_foreign_keys_adds_join_neighbours():
    """account 表的外键邻居应包含 district（account.district_id → district）。"""
    added = expand_foreign_keys("financial", ["account"], max_add=5)
    assert "district" in added


def test_expand_respects_max_add():
    added = expand_foreign_keys("financial", ["account", "disp"], max_add=2)
    assert len(added) <= 2


def test_extract_terms_drops_stopwords_and_short_tokens():
    terms = extract_terms("What is the average SAT score for schools in the district?")
    assert "sat" in terms
    assert "the" not in terms
    assert all(len(t) >= 3 for t in terms)


async def test_retrieve_degrades_without_store():
    """没有 store 时只走 BM25，不应抛错，debug 里应标明向量为空。"""
    result = await retrieve("california_schools", "SAT score of schools", store=None)
    assert result.tables
    assert result.debug["vector"] == []
    assert result.debug["bm25"]


@pytest.mark.skipif(not _pg_up(), reason="本地 PostgreSQL 未启动")
async def test_retrieve_with_vector_and_values():
    """有 store 时两路都应命中，且能给出库内真实值提示。"""
    from aegis_sql.memory import open_memory
    from aegis_sql.rag.vector import build_vector_index

    async with open_memory() as mem:
        await build_vector_index("california_schools", mem.store, namespace="test_schema")
        result = await retrieve(
            "california_schools",
            "Students in Los Angeles county with high SAT scores",
            store=mem.store,
            namespace="test_schema",
        )
    names = result.table_names()
    assert "satscores" in names
    assert result.debug["vector"]
    assert result.value_hints

def test_expand_reaches_two_hop_neighbour():
    """外键扩展要能走到 2 跳：financial #234 需要 account→disp→client。"""
    added = expand_foreign_keys(
        "financial",
        ["loan", "card", "order", "account", "trans"],
        max_add=5,
        question="annual customer review for accounts at a branch",
    )
    assert "client" in added
    assert "district" in added
