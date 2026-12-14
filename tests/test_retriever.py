"""混合检索器的测试：外键扩展 / 词提取 / 两路融合 / 无向量降级。"""

import socket
from pathlib import Path
from types import SimpleNamespace

import pytest

from aegis_sql.rag import retriever as retriever_module
from aegis_sql.rag.retriever import expand_foreign_keys, extract_terms, retrieve

DATA_OK = Path("data/bird_mini_dev/minidev/MINIDEV/dev_tables.json").exists()


def _pg_up() -> bool:
    try:
        with socket.create_connection(("127.0.0.1", 5432), timeout=1):
            return True
    except OSError:
        return False


@pytest.mark.integration
@pytest.mark.bird
@pytest.mark.skipif(not DATA_OK, reason="BIRD 数据未下载")
def test_expand_foreign_keys_adds_join_neighbours():
    """account 表的外键邻居应包含 district（account.district_id → district）。"""
    added = expand_foreign_keys("financial", ["account"], max_add=5)
    assert "district" in added


@pytest.mark.integration
@pytest.mark.bird
@pytest.mark.skipif(not DATA_OK, reason="BIRD 数据未下载")
def test_expand_respects_max_add():
    added = expand_foreign_keys("financial", ["account", "disp"], max_add=2)
    assert len(added) <= 2


def test_extract_terms_drops_stopwords_and_short_tokens():
    terms = extract_terms("What is the average SAT score for schools in the district?")
    assert "sat" in terms
    assert "the" not in terms
    assert all(len(t) >= 3 for t in terms)


@pytest.mark.integration
@pytest.mark.bird
@pytest.mark.skipif(not DATA_OK, reason="BIRD 数据未下载")
async def test_retrieve_degrades_without_store():
    """没有 store 时只走 BM25，不应抛错，debug 里应标明向量为空。"""
    result = await retrieve("california_schools", "SAT score of schools", store=None)
    assert result.tables
    assert result.debug["vector"] == []
    assert result.debug["bm25"]


@pytest.mark.integration
@pytest.mark.bird
@pytest.mark.postgres
@pytest.mark.pgvector
@pytest.mark.skipif(not DATA_OK, reason="BIRD 数据未下载")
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

@pytest.mark.integration
@pytest.mark.bird
@pytest.mark.skipif(not DATA_OK, reason="BIRD 数据未下载")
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


def test_extract_terms_returns_empty_for_nonpositive_limit():
    """limit 为零或负数时不应意外返回一个 token。"""
    assert extract_terms("average SAT score", limit=0) == []
    assert extract_terms("average SAT score", limit=-1) == []



async def test_retrieve_keeps_sources_from_all_candidate_lists(monkeypatch):
    """融合结果在各路 top_k 截断前出现时，来源标签仍应完整。"""
    bm25_docs = [SimpleNamespace(table="schools"), SimpleNamespace(table="satscores")]
    vector_hits = [
        {"table": "satscores", "score": 0.9, "text": ""},
        {"table": "frpm", "score": 0.8, "text": ""},
    ]

    monkeypatch.setattr(
        retriever_module,
        "bm25_search",
        lambda *args, **kwargs: [(doc, 1.0) for doc in bm25_docs],
    )

    async def fake_vector_search(*args, **kwargs):
        return vector_hits

    monkeypatch.setattr(retriever_module, "vector_search", fake_vector_search)
    monkeypatch.setattr(retriever_module, "load_docs", lambda db_id: bm25_docs)

    result = await retriever_module.retrieve(
        "sample",
        "query",
        store=object(),
        top_k=1,
        vector_k=2,
        expand=False,
        align_values=False,
    )

    assert result.tables[0].table == "satscores"
    assert result.tables[0].sources == ("bm25", "vector")


async def test_retrieve_keeps_value_hints_separate_for_same_named_columns(monkeypatch):
    """不同表的同名列必须分别保留值提示，不能按列名混合。"""
    hits = [
        {"table": "students", "column": "name", "value": "Alice"},
        {"table": "teachers", "column": "name", "value": "Taylor"},
        {"table": "students", "column": "name", "value": "Bob"},
        {"table": "teachers", "column": "name", "value": "Jordan"},
    ]
    monkeypatch.setattr(retriever_module, "bm25_search", lambda *args, **kwargs: [])
    monkeypatch.setattr(retriever_module, "load_docs", lambda db_id: [])
    monkeypatch.setattr(retriever_module, "fts_search", lambda *args, **kwargs: hits)

    result = await retrieve("sample", "Alice Taylor", store=None, expand=False)

    assert result.value_hints == {
        "students.name": ["Alice", "Bob"],
        "teachers.name": ["Taylor", "Jordan"],
    }
    assert "name" not in result.value_hints
