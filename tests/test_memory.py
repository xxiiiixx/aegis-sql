"""PostgreSQL 双层记忆封装的测试。

配置测试可离线运行；checkpoint/store 往返测试需要本地 PostgreSQL。
"""

import socket

import pytest

from aegis_sql import memory
from aegis_sql.config import Settings, get_settings
from aegis_sql.memory import build_index_config, open_memory


def _pg_up() -> bool:
    try:
        with socket.create_connection(("127.0.0.1", 5432), timeout=1):
            return True
    except OSError:
        return False


def test_settings_read_from_env():
    """配置应从 .env 读出连接串与运行时参数。"""
    settings = get_settings()
    assert settings.pg_dsn.startswith("postgresql://")
    assert settings.sql_hard_limit == 100
    assert settings.max_retry == 3


def test_index_config_degrades_without_embedding():
    """没有 Embedding Key 时不应构造向量索引，store 退化为纯 KV。"""
    settings = Settings(pg_dsn="postgresql://x/y", embedding_api_key="", embedding_base_url="")
    assert build_index_config(settings) is None

    embed = lambda texts: [[0.1] * 4 for _ in texts]
    cfg = build_index_config(settings, embed=embed)
    assert cfg == {"dims": settings.embedding_dims, "embed": embed}


@pytest.mark.integration
@pytest.mark.postgres
@pytest.mark.skipif(not _pg_up(), reason="本地 PostgreSQL 未启动")
async def test_memory_checkpoint_roundtrip_and_close():
    """写入一次 checkpoint 并能读回历史；退出上下文后连接池应关闭。"""
    from typing import TypedDict

    from langgraph.graph import END, START, StateGraph

    class S(TypedDict):
        x: int

    async def node(state: S) -> dict:
        return {"x": state["x"] + 1}

    async with open_memory() as mem:
        graph = StateGraph(S)
        graph.add_node("n", node)
        graph.add_edge(START, "n")
        graph.add_edge("n", END)
        app = graph.compile(checkpointer=mem.saver)

        config = {"configurable": {"thread_id": "test-2.3-roundtrip"}}
        result = await app.ainvoke({"x": 1}, config)
        assert result == {"x": 2}

        history = [snap async for snap in app.aget_state_history(config)]
        assert len(history) >= 1
        assert history[0].values["x"] == 2

        await mem.store.aput(("test", "ns"), "k1", {"v": 1})
        item = await mem.store.aget(("test", "ns"), "k1")
        assert item is not None and item.value == {"v": 1}

        pool = mem.pool

    assert pool.closed is True


def test_base_url_normalization_strips_embeddings_suffix():
    """用户把完整端点 .../v1/embeddings 填进 BASE_URL 时，必须剥掉尾部，避免 /embeddings/embeddings。"""
    s = Settings(
        pg_dsn="postgresql://x/y",
        embedding_base_url="https://api.example.com/v1/embeddings/",
        embedding_api_key="sk-test",
        embedding_model="BAAI/bge-m3",
    )
    cfg = build_index_config(s)
    assert cfg is not None
    base = getattr(cfg["embed"], "openai_api_base", "") or ""
    assert base.rstrip("/").endswith("/v1")
    assert not base.rstrip("/").endswith("/embeddings")


async def test_open_memory_closes_pool_when_startup_fails(monkeypatch):
    """连接池启动失败时也必须走 finally，避免半开连接池泄漏。"""
    pools = []

    class FailingPool:
        def __init__(self, **kwargs):
            self.closed = False
            pools.append(self)

        async def open(self, **kwargs):
            raise RuntimeError("connection failed")

        async def close(self):
            self.closed = True

    monkeypatch.setattr(memory, "AsyncConnectionPool", FailingPool)
    settings = Settings(pg_dsn="postgresql://user:pass@localhost/db")

    with pytest.raises(RuntimeError, match="connection failed"):
        async with open_memory(settings, setup=False):
            pytest.fail("pool startup should have failed")

    assert len(pools) == 1
    assert pools[0].closed is True
