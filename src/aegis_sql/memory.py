"""PostgreSQL 双层记忆：断点快照（checkpoint）+ 长期记忆（store）。

两个组件共用同一个连接池，避免每次请求新建连接；store 是否带向量索引取决于是否配置了 Embedding。
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass

from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.store.postgres.aio import AsyncPostgresStore
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

from aegis_sql.config import Settings, get_settings


@dataclass
class Memory:
    """一次请求生命周期内可用的两个记忆组件。"""

    saver: AsyncPostgresSaver
    store: AsyncPostgresStore
    pool: AsyncConnectionPool


def build_index_config(settings: Settings, embed: Callable | None = None) -> dict | None:
    """构造 store 的向量索引配置。
    输入: settings, embed（可注入的嵌入函数，便于测试）
    输出: {"dims": n, "embed": fn} 或 None（未配置 Embedding 时退化为纯 KV）
    步骤:
      ├─ 1. 有显式传入的 embed 就用它（测试路径）
      └─ 2. 否则仅当 Key/BaseURL 齐备时构造 OpenAI 兼容的 Embeddings
    """
    if embed is not None:
        return {"dims": settings.embedding_dims, "embed": embed}
    if not settings.embedding_ready:
        return None

    from langchain_openai import OpenAIEmbeddings

    # OpenAI 兼容客户端会自动拼 /embeddings；用户若把完整端点填进 BASE_URL 会变成 /embeddings/embeddings
    base_url = settings.embedding_base_url.rstrip("/").removesuffix("/embeddings")
    embeddings = OpenAIEmbeddings(
        model=settings.embedding_model,
        base_url=base_url,
        api_key=settings.embedding_api_key,
        check_embedding_ctx_length=False,
    )
    return {"dims": settings.embedding_dims, "embed": embeddings}


@asynccontextmanager
async def open_memory(
    settings: Settings | None = None,
    *,
    setup: bool = True,
    embed: Callable | None = None,
    min_size: int = 1,
    max_size: int = 5,
) -> AsyncIterator[Memory]:
    """打开一个共享连接池，产出 saver + store，退出时关闭连接池。
    输入: settings（默认读 .env）, setup（是否建表/迁移）, embed（测试用嵌入函数）
    输出: async context manager -> Memory
    步骤:
      ├─ 1. 建 AsyncConnectionPool，必须带 autocommit + prepare_threshold=0
      ├─ 2. 用同一个池实例化 saver 与 store（不各自建池，省连接）
      ├─ 3. setup=True 时跑迁移（幂等）
      └─ 4. finally 关闭池，保证测试与进程退出不泄漏连接
    """
    settings = settings or get_settings()
    pool = AsyncConnectionPool(
        conninfo=settings.pg_dsn,
        min_size=min_size,
        max_size=max_size,            # 连接池大小，默认 1~5，避免每次请求新建连接
        open=False,                   # 先不打开连接池，后续 await pool.open() 再打开
        kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row},   # 默认自动提交事务 禁用自动准备语句阈值机制 查询结果按字典形式返回
    )
    try:
        await pool.open(wait=True, timeout=10)   # 等待连接池打开，超时 10 秒
        saver = AsyncPostgresSaver(conn=pool)
        store = AsyncPostgresStore(conn=pool, index=build_index_config(settings, embed))
        if setup:
            await saver.setup()
            await store.setup()
        yield Memory(saver=saver, store=store, pool=pool)
    finally:
        await pool.close()
