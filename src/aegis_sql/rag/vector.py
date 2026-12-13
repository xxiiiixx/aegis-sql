"""表文档的向量通道：写入 pgvector（AsyncPostgresStore）并做语义召回。

没有 Embedding Key 时用 `hashing_embed` 占位——它只保证“同词命中”，不具备语义能力，
仅用于把流水线接通与跑测试；配置好 Key 后同一套接口直接换成真实嵌入，无需改调用方。
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Callable

from langgraph.store.postgres.aio import AsyncPostgresStore

from aegis_sql.config import get_settings
from aegis_sql.rag.indexer import load_docs, tokenize

SCHEMA_NAMESPACE = "schema"


def hashing_embed(dims: int | None = None, texts: list[str] | None = None):
    """确定性的哈希袋词向量，仅作离线占位。
    输入: dims（默认取配置 1024）
    输出: 一个可调用的嵌入函数
    步骤:
      ├─ 1. 分词后对每个 token 做 sha256
      ├─ 2. 用前 4 字节决定落在哪一维，用第 5 字节决定正负号
      └─ 3. L2 归一化，保证与 cosine 距离兼容
    """
    dims = get_settings().embedding_dims if dims is None else dims
    if dims <= 0:
        raise ValueError("dims must be a positive integer")
    _ = texts  # 保留旧签名兼容；该函数始终返回嵌入闭包

    def _embed(batch: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for text in batch:
            vec = [0.0] * dims
            for token in tokenize(text):
                digest = hashlib.sha256(token.encode()).digest()
                index = int.from_bytes(digest[:4], "big") % dims
                sign = 1.0 if digest[4] % 2 else -1.0
                vec[index] += sign
            norm = math.sqrt(sum(x * x for x in vec)) or 1.0
            out.append([x / norm for x in vec])
        return out

    return _embed


async def build_vector_index(
    db_id: str,
    store: AsyncPostgresStore,
    embed: Callable | None = None,  # 保留旧签名兼容；实际嵌入由 store 配置决定
    namespace: str = SCHEMA_NAMESPACE,
) -> dict:
    """把某个库的表文档写进 store 的 ("schema", db_id) 命名空间。
    输入: db_id, store（带 index 的 AsyncPostgresStore）
    输出: {db_id, tables} 统计
    步骤:
      ├─ 1. 读 BM25 用的同一份表文档，保证两路语料一致
      ├─ 2. 每张表一条记录，key=表名，value 里带 text 与 columns
      └─ 3. store 在写入时按配置自动向量化并落 store_vectors（HNSW）
    """
    docs = load_docs(db_id)
    for doc in docs:
        await store.aput(
            (namespace, db_id),
            doc.table,
            {"table": doc.table, "text": doc.text, "columns": doc.columns},
        )
    return {"db_id": db_id, "tables": len(docs)}


async def vector_search(
    store: AsyncPostgresStore,
    db_id: str,
    query: str,
    top_k: int = 5,
    namespace: str = SCHEMA_NAMESPACE,
) -> list[dict]:
    """在向量索引里按语义相似度召回表。
    输入: store, db_id, query, top_k
    输出: [{"table", "score", "text"}]，按相似度降序
    """
    items = await store.asearch((namespace, db_id), query=query, limit=top_k)
    return [
        {
            "table": item.key,
            "score": float(item.score or 0.0),
            "text": (item.value or {}).get("text", ""),
        }
        for item in items
    ]
