"""表召回率评测：BM25 / 向量 / RRF / RRF+外键扩展 四种策略对比。

用法:
  uv run python evals/recall_eval.py --limit 100          # 快速看趋势
  uv run python evals/recall_eval.py --build --limit 500  # 先建向量索引再全量
"""

from __future__ import annotations

import argparse
import asyncio
import json
import pathlib
import sys
import time

import sqlglot
from sqlglot import exp

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from aegis_sql.memory import open_memory
from aegis_sql.rag.fusion import rrf_fuse
from aegis_sql.rag.indexer import bm25_search, build_index, load_docs
from aegis_sql.rag.retriever import expand_foreign_keys
from aegis_sql.rag.vector import build_vector_index, vector_search

QUESTIONS = pathlib.Path("data/bird_mini_dev/mini_dev_sqlite_2026.jsonl")


def gold_tables(sql: str) -> set[str]:
    """从金标 SQL 里取出真实引用的表（排除 CTE 名）。"""
    ast = sqlglot.parse_one(sql, read="sqlite")
    ctes = {c.alias_or_name.lower() for c in ast.find_all(exp.CTE) if c.alias_or_name}
    return {
        t.name.lower()
        for t in ast.find_all(exp.Table)
        if t.name and t.name.lower() not in ctes
    }


def _table_count(db_id: str) -> int:
    """某个库有多少张表（用于区分“top-5 等于全库”的假高分）。"""
    try:
        return len(load_docs(db_id))
    except Exception:
        return 0


def recall_at(ranked: list[str], gold: set[str], k: int) -> bool:
    """金标表是否全部落在前 k 名里（大小写不敏感，BIRD 里有 Country/Patient 这种大写表名）。"""
    return gold.issubset({name.lower() for name in ranked[:k]})


async def one_question(row: dict, store, sem: asyncio.Semaphore) -> dict:
    """单题：分别拿两路排名，再算四种策略的命中情况。"""
    db_id, question = row["db_id"], row["question"]
    gold = gold_tables(row["SQL"])

    bm25 = [doc.table for doc, _ in bm25_search(db_id, question, top_k=10)]
    vector_error = False
    async with sem:
        try:
            vec_hits = await vector_search(store, db_id, question, top_k=10)
            vector = [h["table"] for h in vec_hits]
        except Exception:
            vector = []
            vector_error = True

    fused = [name for name, _ in rrf_fuse([bm25, vector], top_k=10)]
    # 外键扩展只针对“最终会进 Prompt 的 top-5 表”，补进来的邻居也算候选集
    expanded = fused[:5] + expand_foreign_keys(db_id, fused[:5], max_add=5, question=question)

    out = {"db_id": db_id, "gold": sorted(gold), "gold_size": len(gold), "vector_error": vector_error}
    for label, ranked in (("bm25", bm25), ("vector", vector), ("rrf", fused), ("rrf+fk", expanded)):
        out[f"{label}@5"] = recall_at(ranked, gold, 5)
        out[f"{label}@8"] = recall_at(ranked, gold, 8)
    # 最终候选集（融合 top-5 + 外键邻居），这才是真正要塞给 LLM 的表集合
    out["final"] = gold.issubset({name.lower() for name in expanded})
    return out


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--concurrency", type=int, default=5)
    parser.add_argument("--build", action="store_true", help="先建 BM25 与向量索引")
    args = parser.parse_args()

    rows = [json.loads(line) for line in QUESTIONS.read_text().splitlines()][: args.limit]
    if args.build:
        db_ids = sorted({r["db_id"] for r in rows})
        for db_id in db_ids:
            build_index(db_id)
        async with open_memory() as mem:
            for db_id in db_ids:
                stats = await build_vector_index(db_id, mem.store)
                print(f"  向量索引 {db_id}: {stats['tables']} 表")

    sem = asyncio.Semaphore(args.concurrency)
    started = time.time()
    async with open_memory() as mem:
        results = await asyncio.gather(*(one_question(r, mem.store, sem) for r in rows))

    errors = sum(1 for r in results if r.get("vector_error"))
    print(f"\n题数 {len(results)} | 耗时 {time.time() - started:.1f}s | 向量调用失败 {errors} 题")
    print(f"{'策略':10s} {'Recall@5':>10s} {'Recall@8':>10s}")
    for label in ("bm25", "vector", "rrf", "rrf+fk"):
        r5 = sum(r[f"{label}@5"] for r in results) / len(results)
        r8 = sum(r[f"{label}@8"] for r in results) / len(results)
        print(f"{label:10s} {r5:10.1%} {r8:10.1%}")
    final = sum(r["final"] for r in results) / len(results)
    print(f"{'最终候选集':10s} {final:10.1%}   (融合 top-5 + 外键补表)")

    db_stats: dict[str, list[dict]] = {}
    for r in results:
        db_stats.setdefault(r["db_id"], []).append(r)

    # 表数 <= 5 的库，top-5 等于全库，Recall 必然 100%，剔除后才反映真实难度
    nontrivial_ids = {db for db in db_stats if _table_count(db) > 5}
    nontrivial = [r for r in results if r["db_id"] in nontrivial_ids]
    print(f"\n可分辨子集（库表数 > 5）: {len(nontrivial)} 题")
    print(f"{'策略':10s} {'Recall@5':>10s} {'Recall@8':>10s}")
    for label in ("bm25", "vector", "rrf", "rrf+fk"):
        r5 = sum(r[f"{label}@5"] for r in nontrivial) / max(len(nontrivial), 1)
        r8 = sum(r[f"{label}@8"] for r in nontrivial) / max(len(nontrivial), 1)
        print(f"{label:10s} {r5:10.1%} {r8:10.1%}")

    print("\n按库（rrf+fk@5）:")
    for db_id, items in sorted(db_stats.items()):
        hit = sum(1 for i in items if i["rrf+fk@5"]) / len(items)
        print(f"  {db_id:26s} {len(items):3d} 题  表数={_table_count(db_id):2d}  {hit:5.1%}")


if __name__ == "__main__":
    asyncio.run(main())
