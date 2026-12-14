"""向量通道与 RRF 融合的测试。

向量部分需要本地 PostgreSQL + pgvector；无库或无数据时自动跳过。
"""

import math
import socket

import pytest

from aegis_sql.memory import open_memory
from aegis_sql.rag.fusion import rrf_fuse
from aegis_sql.rag.indexer import data_root
from aegis_sql.rag.vector import build_vector_index, hashing_embed, vector_search


def _pg_up() -> bool:
    try:
        with socket.create_connection(("127.0.0.1", 5432), timeout=1):
            return True
    except OSError:
        return False


DATA_OK = (data_root() / "dev_tables.json").exists()
DB = "california_schools"


def test_hashing_embed_is_deterministic_and_normalized():
    """占位嵌入必须可复现且已归一化，否则 cosine 检索会失真。"""
    embed = hashing_embed()
    a = embed(["free meal count"])[0]
    b = embed(["free meal count"])[0]
    assert a == b
    assert len(a) == 1024
    assert abs(math.sqrt(sum(x * x for x in a)) - 1.0) < 1e-6
    with pytest.raises(ValueError, match="positive integer"):
        hashing_embed(dims=0)


@pytest.mark.integration
@pytest.mark.bird
@pytest.mark.postgres
@pytest.mark.pgvector
@pytest.mark.skipif(not DATA_OK, reason="BIRD 数据未下载")
@pytest.mark.skipif(not _pg_up(), reason="本地 PostgreSQL 未启动")
async def test_build_vector_index_and_search():
    """表文档写入 pgvector 后，语义检索应能召回对应表。"""
    async with open_memory(embed=hashing_embed()) as mem:
        stats = await build_vector_index(DB, mem.store, namespace="test_schema")
        assert stats["tables"] >= 3

        hits = await vector_search(mem.store, DB, "SAT test takers score 1500", 3, namespace="test_schema")
        assert hits
        assert hits[0]["table"] == "satscores"
        scores = [h["score"] for h in hits]
        assert scores == sorted(scores, reverse=True)


@pytest.mark.integration
@pytest.mark.bird
@pytest.mark.postgres
@pytest.mark.pgvector
@pytest.mark.skipif(not DATA_OK, reason="BIRD 数据未下载")
@pytest.mark.skipif(not _pg_up(), reason="本地 PostgreSQL 未启动")
async def test_vector_search_isolated_by_namespace():
    """不同库写在不同命名空间，互不串库。"""
    async with open_memory(embed=hashing_embed()) as mem:
        await build_vector_index(DB, mem.store, namespace="test_schema")
        await build_vector_index("toxicology", mem.store, namespace="test_schema")
        hits = await vector_search(mem.store, "toxicology", "molecule atom bond", 3, namespace="test_schema")
        assert hits
        assert all(h["table"] in {"atom", "bond", "connected", "molecule", "element"} for h in hits)


def test_rrf_fuse_merges_and_ranks():
    """RRF 应把两路都靠前的名字排到最前，并保持确定性。"""
    fused = rrf_fuse([["satscores", "schools"], ["schools", "satscores"]], k=60)
    assert fused[0][0] in {"satscores", "schools"}
    names = [n for n, _ in fused]
    assert set(names) == {"satscores", "schools"}

    single = rrf_fuse([["a", "b", "c"]], top_k=2)
    assert [n for n, _ in single] == ["a", "b"]
    assert rrf_fuse([["a", "b"]], top_k=0) == []
    with pytest.raises(ValueError, match="top_k"):
        rrf_fuse([["a", "b"]], top_k=-1)
