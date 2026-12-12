"""基于 FastMCP 的 SQLite 只读工具服务端。

对 Agent 暴露三个工具：读结构、采样真实取值、执行只读查询。
所有连接都用 file:...?mode=ro 打开，写操作在数据库层就失败——这是护栏之外的第二道防线。
"""

from __future__ import annotations

import csv
import io
import json
import os
import re
import sqlite3
import time
from functools import lru_cache
from pathlib import Path

from fastmcp import FastMCP

mcp = FastMCP("aegis-sql-sqlite")

DB_ID_RE = re.compile(r"^[a-z0-9_]+$")
DEFAULT_MAX_ROWS = 100

# SQLite 只读查询所需的最小操作集合；其他操作默认拒绝。
_READONLY_SQLITE_ACTIONS = frozenset(
    {
        sqlite3.SQLITE_SELECT,
        sqlite3.SQLITE_READ,
        sqlite3.SQLITE_FUNCTION,
        sqlite3.SQLITE_RECURSIVE,
    }
)


def _readonly_authorizer(
    action: int,
    _arg1: str | None,
    arg2: str | None,
    _database: str | None,
    _source: str | None,
) -> int:
    """只允许查询所需的 SQLite 操作，避免 SQL 绕过 AST 护栏执行管理或写操作。
    输入: SQLite authorizer 回调参数
    输出: SQLITE_OK（允许）或 SQLITE_DENY（拒绝）
    步骤:
      ├─ 1. 只放行 SELECT、读取、函数调用和递归 CTE
      ├─ 2. 单独禁止 load_extension，避免运行时加载扩展
      └─ 3. 其余操作一律拒绝，包括写入、ATTACH/DETACH 和 PRAGMA
    """
    if action not in _READONLY_SQLITE_ACTIONS:
        return sqlite3.SQLITE_DENY

    # SQLite 将函数名放在 SQLITE_FUNCTION 回调的 arg2 中。
    if action == sqlite3.SQLITE_FUNCTION and (arg2 or "").casefold() == "load_extension":
        return sqlite3.SQLITE_DENY

    return sqlite3.SQLITE_OK


def _data_root() -> Path:
    """返回 BIRD Mini-Dev 的 MINIDEV 目录。
    输入: 无（读环境变量 AEGIS_DATA_DIR，默认 data/bird_mini_dev）
    输出: 绝对路径
    """
    base = Path(os.environ.get("AEGIS_DATA_DIR", "data/bird_mini_dev"))
    return base.resolve() / "minidev" / "MINIDEV"


def _db_path(db_id: str) -> Path:
    """定位某个库的 sqlite 文件，并做白名单校验（防路径穿越）。
    输入: db_id（如 california_schools）
    输出: sqlite 文件绝对路径
    步骤:
      ├─ 1. db_id 只允许小写字母/数字/下划线
      └─ 2. 文件必须真实存在于 dev_databases/<db_id>/
    """
    if not DB_ID_RE.match(db_id or ""):
        raise ValueError(f"非法 db_id: {db_id!r}")
    path = _data_root() / "dev_databases" / db_id / f"{db_id}.sqlite"
    if not path.is_file():
        raise ValueError(f"未知 db_id: {db_id}")
    return path


def _connect(db_id: str) -> sqlite3.Connection:
    """以严格只读方式打开数据库。"""
    return sqlite3.connect(f"file:{_db_path(db_id)}?mode=ro", uri=True)


def _quote(name: str) -> str:
    """把标识符包成双引号，避免列名里的空格/括号把 SQL 弄坏。"""
    return '"' + name.replace('"', '""') + '"'


@lru_cache(maxsize=1)
def _dev_tables() -> dict[str, dict]:
    """加载 dev_tables.json，作为官方 schema 元数据（含外键关系）。"""
    raw = json.loads((_data_root() / "dev_tables.json").read_text())
    return {item["db_id"]: item for item in raw}


@lru_cache(maxsize=256)
def _column_descriptions(db_id: str, table: str) -> dict[str, str]:
    """读取 database_description/<table>.csv 里的人工列说明。
    输入: db_id, table
    输出: {列名: 说明}；文件不存在时返回空字典
    """
    path = _data_root() / "dev_databases" / db_id / "database_description" / f"{table}.csv"
    if not path.is_file():
        return {}
    # 部分 CSV 混有 Windows-1252 字节，解码失败时逐级回退，避免整个工具调用炸掉
    raw = path.read_bytes()
    text = None
    for encoding in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            text = raw.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    if text is None:
        text = raw.decode("utf-8", errors="replace")
    rows = list(csv.DictReader(io.StringIO(text)))
    return {
        (row.get("original_column_name") or "").strip(): (row.get("column_description") or "").strip()
        for row in rows
        if (row.get("original_column_name") or "").strip()
    }


def get_database_schema(db_id: str, tables: list[str] | None = None) -> dict:
    """读取某个库的表结构（列名/类型/主键/外键/人工说明）。
    输入: db_id（库名）, tables（只看这些表，None 表示全部）
    输出: {db_id, tables: {表名: {columns:[...], foreign_keys:[...]}}}
    步骤:
      ├─ 1. 只读打开库，列出非系统表
      ├─ 2. 每张表取 PRAGMA table_info（列类型/非空/主键）
      ├─ 3. 外键优先用 sqlite 定义，缺失时回退 dev_tables.json 的官方关系
      └─ 4. 合并 database_description 里的人话列说明
    """
    conn = _connect(db_id)
    try:
        names = [
            r[0]
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type IN ('table','view') AND name NOT LIKE 'sqlite_%' ORDER BY name"
            )
        ]
        wanted = names if tables is None else [t for t in tables if t in names]
        fk_map = _foreign_keys_from_dev_tables(db_id)

        out: dict[str, dict] = {}
        for table in wanted:
            descriptions = _column_descriptions(db_id, table)
            columns = [
                {
                    "name": row[1],
                    "type": row[2],
                    "not_null": bool(row[3]),
                    "primary_key": bool(row[5]),
                    "description": descriptions.get(row[1], ""),
                }
                for row in conn.execute(f"PRAGMA table_info({_quote(table)})")
            ]
            out[table] = {
                "columns": columns,
                "foreign_keys": fk_map.get(table, []) or _foreign_keys_from_sqlite(conn, table),
            }
        return {"db_id": db_id, "tables": out}
    finally:
        conn.close()


def _foreign_keys_from_sqlite(conn: sqlite3.Connection, table: str) -> list[dict]:
    """读取 sqlite 自带的外键定义（BIRD 多数库没建外键，故只作补充）。"""
    rows = conn.execute(f"PRAGMA foreign_key_list({_quote(table)})").fetchall()
    return [
        {"from": f"{table}.{r[3]}", "to": f"{r[2]}.{r[4]}"} for r in rows if r[3] and r[4]
    ]


def _foreign_keys_from_dev_tables(db_id: str) -> dict[str, list[dict]]:
    """把 dev_tables.json 的列索引型外键翻译成 {表: [{from,to}]}。
    输入: db_id
    输出: {表名: [{"from": "表.列", "to": "表.列"}]}
    """
    meta = _dev_tables().get(db_id)
    if not meta:
        return {}
    table_names: list[str] = meta["table_names_original"]
    columns: list[list] = meta["column_names_original"]

    def resolve(col_index: int) -> str | None:
        table_index, col_name = columns[col_index]
        if table_index < 0 or not col_name:
            return None
        return f"{table_names[table_index]}.{col_name}"

    mapping: dict[str, list[dict]] = {}
    for from_idx, to_idx in meta.get("foreign_keys", []):
        src, dst = resolve(from_idx), resolve(to_idx)
        if not src or not dst:
            continue
        mapping.setdefault(src.split(".")[0], []).append({"from": src, "to": dst})
    return mapping


def sample_table_values(
    db_id: str,
    table: str,
    columns: list[str],
    query_terms: list[str] | None = None,
    limit: int = 10,
) -> dict:
    """采样某几列的真实取值，用来把用户口语对齐到库内存储值。
    输入: db_id, table, columns（要采样的列）, query_terms（模糊匹配词，None 表示直接采样）, limit
    输出: {db_id, table, values: {列名: [真实值]}}
    步骤:
      ├─ 1. 校验表名与列名都在库里（防注入）
      ├─ 2. 有 query_terms 时按大小写不敏感 LIKE 过滤
      └─ 3. 每列去重后取前 limit 个非空值
    """
    conn = _connect(db_id)
    try:
        existing = [r[1] for r in conn.execute(f"PRAGMA table_info({_quote(table)})")]
        if not existing:
            raise ValueError(f"未知表: {table}")
        unknown = [c for c in columns if c not in existing]
        if unknown:
            raise ValueError(f"未知列: {', '.join(unknown)}")

        values: dict[str, list] = {}
        for column in columns:
            sql = f"SELECT DISTINCT {_quote(column)} FROM {_quote(table)} WHERE {_quote(column)} IS NOT NULL"
            params: list[str] = []
            if query_terms:
                clauses = [
                    f"LOWER(CAST({_quote(column)} AS TEXT)) LIKE ?" for _ in query_terms
                ]
                sql += " AND (" + " OR ".join(clauses) + ")"
                params = [f"%{term.lower()}%" for term in query_terms]
            sql += " LIMIT ?"
            values[column] = [row[0] for row in conn.execute(sql, [*params, limit])]
        return {"db_id": db_id, "table": table, "values": values}
    finally:
        conn.close()


def execute_readonly_sql(
    db_id: str,
    sql: str,
    timeout_sec: float = 5.0,
    max_rows: int = DEFAULT_MAX_ROWS,
) -> dict:
    """在只读沙箱里执行一条 SQL，超时强杀、行数截断。
    输入: db_id, sql, timeout_sec（秒）, max_rows（返回行上限）
    输出: {ok, columns, rows, row_count, truncated, elapsed_ms} 或 {ok: False, error}
    步骤:
      ├─ 1. 只读连接，并用 Authorizer 限制 SQLite 底层操作
      ├─ 2. 设置 progress handler：超过 timeout_sec 立即中断
      └─ 3. 多取一行用于判断是否被截断
    """
    started = time.monotonic()
    conn = _connect(db_id)
    try:
        deadline = started + timeout_sec
        conn.set_authorizer(_readonly_authorizer)
        conn.set_progress_handler(lambda: 1 if time.monotonic() > deadline else 0, 1000)
        cursor = conn.execute(sql)
        columns = [d[0] for d in cursor.description or []]
        rows = cursor.fetchmany(max_rows + 1)
        truncated = len(rows) > max_rows
        rows = rows[:max_rows]
        return {
            "ok": True,
            "columns": columns,
            "rows": [[_json_safe(v) for v in row] for row in rows],
            "row_count": len(rows),
            "truncated": truncated,
            "elapsed_ms": round((time.monotonic() - started) * 1000, 1),
        }
    except sqlite3.Error as exc:  # 语法错误、超时中断、只读拒绝都由 sqlite3.Error 派生
        return {
            "ok": False,
            "error": f"{type(exc).__name__}: {exc}",
            "elapsed_ms": round((time.monotonic() - started) * 1000, 1),
        }
    finally:
        conn.close()


# 注册为 MCP 工具：函数本身保持可调用（单测可直接调用），同时暴露给 MCP 客户端
mcp.tool(get_database_schema)
mcp.tool(sample_table_values)
mcp.tool(execute_readonly_sql)


def _json_safe(value):
    """把 sqlite 返回的 BLOB 换成可读字符串，保证结果能序列化成 JSON。"""
    if isinstance(value, bytes):
        return f"<blob {len(value)} bytes>"
    return value


def main() -> None:
    """stdio 启动 MCP Server（供 MCPAdapter 作为子进程拉起）。"""
    mcp.run()


if __name__ == "__main__":
    main()
