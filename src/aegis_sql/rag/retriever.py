"""混合检索器：BM25 + 向量 + RRF 融合 + 外键 1-hop 扩展 + 值对齐。

输入一句自然语言问题与目标库，输出“该查哪几张表”和“库里哪些真实值可能对得上”。
这是 Phase 3 子图（3.2）唯一需要的检索入口。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import lru_cache

from langgraph.store.postgres.aio import AsyncPostgresStore

from aegis_sql.rag.fusion import rrf_fuse
from aegis_sql.rag.indexer import (
    bm25_search,
    data_root,
    fts_search,
    load_docs,
    tokenize,
)
from aegis_sql.rag.vector import vector_search

STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "were", "how",
    "many", "much", "what", "which", "who", "whom", "whose", "when", "where", "why",
    "list", "give", "show", "find", "all", "any", "each", "every", "per", "into",
    "than", "then", "there", "their", "them", "they", "have", "has", "had", "its",
    "our", "your", "his", "her", "not", "but", "also", "over", "under", "above",
}


@dataclass
class TableHit:
    """一张被召回的表及其来源。"""

    table: str
    score: float
    sources: tuple[str, ...] = ()  # bm25 / vector / fk_expand


@dataclass
class RetrievalResult:
    """一次检索的完整结果。"""

    db_id: str
    question: str
    tables: list[TableHit] = field(default_factory=list)
    value_hints: dict[str, list[str]] = field(default_factory=dict)
    debug: dict = field(default_factory=dict)

    def table_names(self) -> list[str]:
        """只取表名，方便直接塞进 Prompt。"""
        return [hit.table for hit in self.tables]


@lru_cache(maxsize=16)
def _foreign_key_adjacency(db_id: str) -> dict[str, set[str]]:
    """把官方外键关系转成无向邻接表（表与表之间可 JOIN 就相邻）。
    输入: db_id
    输出: {表名: {相邻表名}}
    """
    raw = json.loads((data_root() / "dev_tables.json").read_text())
    meta = next((item for item in raw if item["db_id"] == db_id), None)
    if not meta:
        return {}

    tables: list[str] = meta["table_names_original"]
    columns: list[list] = meta["column_names_original"]

    def resolve(index: int) -> str | None:
        table_index, _ = columns[index]
        return tables[table_index] if table_index >= 0 else None

    adjacency: dict[str, set[str]] = {}
    for from_idx, to_idx in meta.get("foreign_keys", []):
        a, b = resolve(from_idx), resolve(to_idx)
        if not a or not b or a == b:
            continue
        adjacency.setdefault(a, set()).add(b)
        adjacency.setdefault(b, set()).add(a)
    return adjacency


def expand_foreign_keys(
    db_id: str,
    tables: list[str],
    max_add: int = 5,
    question: str | None = None,
) -> list[str]:
    """把召回表的 1-hop 邻居补进来，避免多表 JOIN 漏掉中间表。
    输入: db_id, tables（已召回的表，按相关性降序）, max_add（最多补几张）, question（用于给邻居排序）
    输出: 新表名列表（去重，按“与问题的相关度”降序；无 question 时按表名字典序）
    步骤:
      ├─ 1. 把已召回表的邻居放进“待选前沿”
      ├─ 2. 按 BM25 分数取最高的一张表加入结果，并把它的邻居也放进前沿（即允许 2 跳）
      └─ 3. 直到补满 max_add 张或前沿为空
    为什么：只取 1 跳、按字典序会漏表——实测 financial #234 需要 account→disp→client 的 2 跳，
    formula_1 #241 的 drivers 也会被 qualifying 按字母序挤掉。
    """
    adjacency = _foreign_key_adjacency(db_id)
    existing = set(tables)
    scores: dict[str, float] = {}
    if question:
        scores = {
            doc.table: score
            for doc, score in bm25_search(db_id, question, top_k=len(load_docs(db_id)))
        }

    frontier: dict[str, float] = {}
    for table in tables:
        for neighbour in adjacency.get(table, ()):
            if neighbour not in existing:
                frontier.setdefault(neighbour, scores.get(neighbour, 0.0))

    added: list[str] = []
    while frontier and len(added) < max_add:
        name = max(frontier, key=lambda n: (frontier[n], n))
        del frontier[name]
        if name in existing or name in added:
            continue
        added.append(name)
        for neighbour in adjacency.get(name, ()):
            if neighbour not in existing and neighbour not in added and neighbour not in frontier:
                frontier[neighbour] = scores.get(neighbour, 0.0)
    return added


def extract_terms(question: str, limit: int = 8) -> list[str]:
    """从问题里挑出可用于值对齐的词（去停用词、去过短词）。
    输入: question, limit
    输出: 词列表，按出现顺序
    """
    terms: list[str] = []
    for token in tokenize(question):
        if len(token) < 3 or token in STOPWORDS or token.isdigit():
            continue
        if token not in terms:
            terms.append(token)
        if len(terms) >= limit:
            break
    return terms


async def retrieve(
    db_id: str,
    question: str,
    store: AsyncPostgresStore | None = None,
    top_k: int = 5,
    vector_k: int = 5,
    expand: bool = True,
    align_values: bool = True,
    namespace: str = "schema",
) -> RetrievalResult:
    """混合检索：两路召回 → RRF 融合 → 外键扩展 → 值对齐。
    输入: db_id, question, store（None 则跳过向量路）, top_k, vector_k, expand, align_values
    输出: RetrievalResult(tables, value_hints, debug)
    步骤:
      ├─ 1. BM25 召回（本地、零成本）
      ├─ 2. 向量召回（需要带 index 的 store）
      ├─ 3. 两路名次做 RRF 融合，取前 top_k 张表
      ├─ 4. 外键 1-hop 扩展，把 JOIN 中间表补到尾部
      └─ 5. 用 FTS5 把问题里的词对到库内真实值，产出 value_hints
    """
    result = RetrievalResult(db_id=db_id, question=question)

    bm25_hits = bm25_search(db_id, question, top_k=max(top_k, vector_k))
    bm25_ranked = [doc.table for doc, _ in bm25_hits]

    vector_ranked: list[str] = []
    vector_scores: dict[str, float] = {}
    if store is not None:
        try:
            vector_hits = await vector_search(
                store, db_id, question, top_k=max(top_k, vector_k), namespace=namespace
            )
            vector_ranked = [hit["table"] for hit in vector_hits]
            vector_scores = {hit["table"]: hit["score"] for hit in vector_hits}
        except Exception as exc:  # noqa: BLE001 - 没有向量索引时退化为单路，而不是整体失败
            result.debug["vector_error"] = f"{type(exc).__name__}: {exc}"

    if vector_ranked:
        fused = rrf_fuse([bm25_ranked, vector_ranked], top_k=top_k)
    else:
        fused = rrf_fuse([bm25_ranked], top_k=top_k)

    additions = (
        expand_foreign_keys(db_id, [name for name, _ in fused[:top_k]], question=question)
        if expand
        else []
    )

    sources: dict[str, list[str]] = {}
    for name in bm25_ranked[:top_k]:
        sources.setdefault(name, []).append("bm25")
    for name in vector_ranked[:top_k]:
        sources.setdefault(name, []).append("vector")

    for name, score in fused:
        result.tables.append(TableHit(table=name, score=round(score, 6), sources=tuple(sources.get(name, ["fused"]))))
    for name in additions:
        result.tables.append(TableHit(table=name, score=0.0, sources=("fk_expand",)))

    if align_values:
        terms = extract_terms(question)
        if terms:
            hits = fts_search(db_id, terms, limit=15)
            for hit in hits:
                bucket = result.value_hints.setdefault(hit["column"], [])
                if hit["value"] not in bucket and len(bucket) < 3:
                    bucket.append(hit["value"])

    result.debug = {
        **result.debug,
        "bm25": bm25_ranked,
        "vector": vector_ranked,
        "vector_scores": {k: round(v, 4) for k, v in vector_scores.items()},
        "fk_added": additions,
        "terms": terms if align_values else [],
        "total_tables_in_db": len(load_docs(db_id)),
    }
    return result
