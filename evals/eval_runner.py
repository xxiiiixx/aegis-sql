"""4.1 评测引擎：批量跑题，算 EX / 首轮通过 / 自愈恢复 / Token / 延迟。

用法:
  uv run python evals/eval_runner.py --limit 50 --concurrency 3
  uv run python evals/eval_runner.py --limit 500 --concurrency 5 --out evals/reports/eval-full.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import pathlib
import sys
import time
from typing import Any

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from langchain_core.callbacks import AsyncCallbackHandler
from langchain_core.messages import BaseMessage
from langchain_openai import ChatOpenAI

from aegis_sql.config import get_settings
from aegis_sql.graph.builder import build_graph
from aegis_sql.graph.state import new_state
from aegis_sql.memory import open_memory
from aegis_sql.rag.indexer import data_root
from aegis_sql.sql_results import normalize_rows, normalize_value

__all__ = ["normalize_rows", "normalize_value"]

QUESTIONS = pathlib.Path("data/bird_mini_dev/mini_dev_sqlite_2026.jsonl")

# 消融配置：G0 无 RAG / G1 +RAG / G2 +自愈 / G3 +多路
CONFIGS: dict[str, dict[str, bool]] = {
    "G0": {"enable_rag": False, "enable_multi": False, "enable_selfheal": False},
    "G1": {"enable_rag": True, "enable_multi": False, "enable_selfheal": False},
    "G2": {"enable_rag": True, "enable_multi": False, "enable_selfheal": True},
    "G3": {"enable_rag": True, "enable_multi": True, "enable_selfheal": True},
}


def stratified_sample(rows: list[dict], n: int = 100, seed: int = 0) -> list[dict]:
    """按库的题目数等比例抽样，保证每个库至少 1 题（小库不被淹没）。"""
    import random
    from collections import defaultdict

    random.seed(seed)
    by_db: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_db[row["db_id"]].append(row)

    total = len(rows)
    picked: list[dict] = []
    for items in by_db.values():
        quota = max(1, round(n * len(items) / total))
        picked.extend(random.sample(items, min(quota, len(items))))
    random.shuffle(picked)
    return picked[:n]


class TokenCounter(AsyncCallbackHandler):
    """累计一次调用链里的 token 用量（prompt / completion）。"""

    def __init__(self) -> None:
        self.prompt_tokens = 0
        self.completion_tokens = 0

    async def on_llm_end(self, response, **kwargs) -> None:
        llm_output = getattr(response, "llm_output", None) or {}
        usage = llm_output.get("token_usage") or {}
        if usage:
            self.prompt_tokens += usage.get("prompt_tokens", 0)
            self.completion_tokens += usage.get("completion_tokens", 0)
            return
        for generation in getattr(response, "generations", []) or []:
            for item in generation:
                message: BaseMessage | None = getattr(item, "message", None)
                meta = getattr(message, "usage_metadata", None) or {}
                if meta:
                    self.prompt_tokens += meta.get("input_tokens", 0)
                    self.completion_tokens += meta.get("output_tokens", 0)
                    return


def execution_accuracy(pred_rows: list[list[Any]], gold_rows: list[list[Any]]) -> bool:
    """EX 判定：归一化后结果集完全一致（含行数）。"""
    return normalize_rows(pred_rows) == normalize_rows(gold_rows)


def score_execution(
    pred_result: dict[str, Any], gold_rows: list[list[Any]] | None
) -> dict[str, bool | None]:
    """返回严格 EX 与完整结果 EX；截断或完整性未知的成功结果不参与 Complete EX。"""
    pred_rows = pred_result.get("rows") or []
    pred_ok = pred_result.get("ok") is True
    pred_truncated = pred_result.get("truncated")

    strict_ex = bool(
        gold_rows is not None
        and pred_ok
        and pred_truncated is False
        and execution_accuracy(pred_rows, gold_rows)
    )

    if gold_rows is None or pred_truncated is True:
        complete_ex = None
    elif pred_ok and pred_truncated is not False:
        # 执行成功但缺少明确的完整性标记，不能作为完整结果参与比较。
        complete_ex = None
    else:
        # 执行失败仍计为错误，避免 Complete EX 因 SQL 执行失败而虚高。
        complete_ex = bool(pred_ok and execution_accuracy(pred_rows, gold_rows))

    return {"strict_ex": strict_ex, "complete_ex": complete_ex}


def execution_metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    """汇总严格 EX、完整结果 EX 与截断率。Gold 执行失败不进入 Complete EX 分母。"""
    total = len(records)
    complete_scores = [r["complete_ex"] for r in records if r["complete_ex"] is not None]
    truncated_count = sum(r.get("pred_truncated") is True for r in records)
    strict_ex = sum(bool(r["ex"]) for r in records) / total if total else 0.0

    return {
        "strict_ex": round(strict_ex, 4),
        "complete_ex": (
            round(sum(complete_scores) / len(complete_scores), 4) if complete_scores else None
        ),
        "complete_questions": len(complete_scores),
        "truncated_count": truncated_count,
        "truncation_rate": round(truncated_count / total, 4) if total else 0.0,
    }


def run_gold(db_id: str, sql: str) -> tuple[list[list[Any]] | None, str | None]:
    """在只读库上执行金标 SQL，返回 (行集, 错误)。"""
    import sqlite3

    path = data_root() / "dev_databases" / db_id / f"{db_id}.sqlite"
    try:
        conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        try:
            return [list(row) for row in conn.execute(sql).fetchall()], None
        finally:
            conn.close()
    except Exception as exc:
        return None, f"{type(exc).__name__}: {exc}"


async def one_question(graph, row: dict, sem: asyncio.Semaphore) -> dict:
    """单题：跑完整图，记录 EX 与各类耗时/用量。"""
    counter = TokenCounter()
    async with sem:
        try:
            out = await graph.ainvoke(
                new_state(row["db_id"], row["question"], row.get("evidence") or ""),
                config={"callbacks": [counter]},
            )
            error = None
        except Exception as exc:
            out, error = {}, f"{type(exc).__name__}: {exc}"

    pred_result = out.get("exec_result") or {}
    pred_rows = pred_result.get("rows") or []
    gold_rows, gold_error = run_gold(row["db_id"], row["SQL"])
    scores = score_execution(pred_result, gold_rows)

    return {
        "question_id": row["question_id"],
        "db_id": row["db_id"],
        "difficulty": row.get("difficulty"),
        "pred_sql": out.get("selected_sql", ""),
        # 保留 ex 字段，兼容现有报告消费者；strict_ex 是明确命名的新字段。
        "ex": scores["strict_ex"],
        "strict_ex": scores["strict_ex"],
        "complete_ex": scores["complete_ex"],
        "pred_truncated": pred_result.get("truncated"),
        "first_pass_ok": bool(pred_result.get("ok")) and (out.get("retry_count") or 0) == 0,
        "recovered": bool(pred_result.get("ok")) and (out.get("retry_count") or 0) > 0,
        "retry_count": out.get("retry_count") or 0,
        "pred_rows": len(pred_rows),
        "gold_rows": len(gold_rows) if gold_rows is not None else None,
        "guardrail_passed": out.get("guardrail_passed"),
        "skipped_by_guardrail": bool(out.get("guardrail_passed") is False and not pred_result.get("ok")),
        "exec_error": out.get("exec_error"),
        "error": error,
        "tokens": counter.prompt_tokens + counter.completion_tokens,
        "gold_error": gold_error,
    }


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="G3", choices=list(CONFIGS))
    parser.add_argument("--sample", default="strat", choices=["strat", "first"])
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument("--concurrency", type=int, default=3)
    parser.add_argument("--out", default="")
    args = parser.parse_args()

    all_rows = [json.loads(line) for line in QUESTIONS.read_text().splitlines()]
    if args.sample == "strat":
        rows = stratified_sample(all_rows, n=args.limit)
    else:
        rows = all_rows[: args.limit]
    settings = get_settings()
    llm = ChatOpenAI(
        model=settings.llm_model,
        base_url=settings.llm_base_url,
        api_key=settings.llm_api_key,
        temperature=0,
        timeout=90,
    )

    sem = asyncio.Semaphore(args.concurrency)
    started = time.time()
    out_path = pathlib.Path(args.out or f"evals/reports/eval-{time.strftime('%Y%m%d-%H%M%S')}.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    partial_path = out_path.with_suffix(".partial.json")

    async with open_memory() as mem:
        graph = build_graph(
            store=mem.store, llm=llm, eval_mode=True, **CONFIGS[args.config]
        )
        tasks = [asyncio.create_task(one_question(graph, row, sem)) for row in rows]
        records = []
        for done, task in enumerate(asyncio.as_completed(tasks), start=1):
            records.append(await task)
            # 每 25 题落一次盘，长跑中途可看进度
            if done % 25 == 0 or done == len(tasks):
                done_ex = sum(1 for r in records if r["ex"])
                progress_metrics = execution_metrics(records)
                partial_path.write_text(
                    json.dumps(
                        {
                            "progress": f"{done}/{len(tasks)}",
                            "ex_so_far": round(done_ex / done, 4),
                            "strict_ex_so_far": progress_metrics["strict_ex"],
                            "complete_ex_so_far": progress_metrics["complete_ex"],
                            "complete_questions_so_far": progress_metrics["complete_questions"],
                            "truncated_so_far": progress_metrics["truncated_count"],
                            "elapsed_sec": round(time.time() - started, 1),
                            "records": records,
                        },
                        ensure_ascii=False,
                    )
                )
                print(f"[进度] {done}/{len(tasks)} 题 | EX {done_ex / done:.1%} | 已用 {time.time() - started:.0f}s", flush=True)

    elapsed = time.time() - started
    total = len(records)
    retried = sum(1 for r in records if r["retry_count"] > 0)
    metrics = execution_metrics(records)
    summary = {
        "questions": total,
        # ex 是历史字段，保留为 Strict EX 的向后兼容别名。
        "ex": metrics["strict_ex"],
        **metrics,
        "first_pass_ok": round(sum(r["first_pass_ok"] for r in records) / total, 4),
        "srr": round(sum(1 for r in records if r["recovered"]) / max(retried, 1), 4),
        "avg_tokens": round(sum(r["tokens"] for r in records) / total, 1),
        "errors": sum(1 for r in records if r["error"]),
        "elapsed_sec": round(elapsed, 1),
        "sec_per_question": round(elapsed / total, 2),
        "model": settings.llm_model,
        "config": args.config,
        "sample": args.sample,
        "limit": args.limit,
        "concurrency": args.concurrency,
    }

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    out_path.write_text(json.dumps({"summary": summary, "records": records}, ensure_ascii=False, indent=2))
    partial_path.unlink(missing_ok=True)
    print("报告:", out_path)


if __name__ == "__main__":
    asyncio.run(main())
