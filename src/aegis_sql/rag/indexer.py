"""离线索引构建：表语义文档（BM25 语料）+ 伴生 FTS5 值索引。

为什么离线做：BM25 与 FTS5 都是本地可算的，没必要每次请求重扫 1.4GB 的库；
构建结果缓存到 data/index_cache，进程重启直接读缓存。
"""

from __future__ import annotations

import json
import re
import sqlite3
import time
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from pathlib import Path

from rank_bm25 import BM25Okapi

from aegis_sql.config import get_settings

TOKEN_RE = re.compile(r"[a-z0-9_]+")
SAMPLE_CAP = 2000          # 每列最多扫多少行做去重采样
VALUE_CAP = 200            # 每列最多保留多少个不同值进 FTS5
MAX_VALUE_LEN = 200        # 超长文本（描述类）不进值索引


@dataclass
class TableDoc:
    """一张表的语义文档，既是 BM25 语料，也是给人看的检索依据。"""

    db_id: str
    table: str
    columns: list[str] = field(default_factory=list)
    text: str = ""


@dataclass
class IndexStats:
    db_id: str
    tables: int
    columns: int
    fts_rows: int
    elapsed_ms: float


def data_root() -> Path:
    """BIRD 数据根目录（与 MCP Server 共用同一套路径推导）。"""
    return Path(get_settings().aegis_data_dir).resolve() / "minidev" / "MINIDEV"


def cache_dir() -> Path:
    """索引缓存目录：data/index_cache/<db>.json 与 <db>_fts.sqlite。"""
    path = Path(get_settings().aegis_data_dir).resolve() / "index_cache"
    path.mkdir(parents=True, exist_ok=True)
    return path


def tokenize(text: str) -> list[str]:
    """统一的英文/数字分词：小写 + 字母数字下划线。
    输入: 任意文本
    输出: token 列表（中文目前按原样保留整段，BIRD 语料是英文，够用）
    """
    return TOKEN_RE.findall(text.lower())


def _read_text_with_fallback(path: Path) -> str:
    """按 UTF-8-BOM → CP1252 → Latin-1 顺序解码，兼容 BIRD 里编码不干净的 CSV。
    输入: 文件路径
    输出: 解码后的文本（永不抛 UnicodeDecodeError）
    """
    raw = path.read_bytes()
    for encoding in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def _column_descriptions(db_id: str, table: str) -> dict[str, str]:
    """读 database_description/<table>.csv 的人工列说明（与 MCP Server 同源）。"""
    path = data_root() / "dev_databases" / db_id / "database_description" / f"{table}.csv"
    if not path.is_file():
        return {}
    import csv
    import io

    # BIRD 的部分 CSV 混了 Windows-1252 字节（如 0x95），必须先解码再交给 csv 解析
    text = _read_text_with_fallback(path)
    rows = list(csv.DictReader(io.StringIO(text)))
    return {
        (r.get("original_column_name") or "").strip(): (r.get("column_description") or "").strip()
        for r in rows
        if (r.get("original_column_name") or "").strip()
    }


def _text_columns(conn: sqlite3.Connection, table: str) -> list[str]:
    """挑出适合建值索引的文本列（TEXT/VARCHAR/无类型声明）。"""
    out = []
    for row in conn.execute(f'PRAGMA table_info("{table}")'):
        col_type = (row[2] or "").upper()
        if "CHAR" in col_type or "TEXT" in col_type or not col_type:
            out.append(row[1])
    return out


def _build_docs(db_id: str, conn: sqlite3.Connection) -> list[TableDoc]:
    """把每张表拼成一段可检索文本：表名 + 列名 + 人工说明。
    输入: db_id, 只读连接
    输出: TableDoc 列表
    """
    tables = [
        r[0]
        for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
        )
    ]
    docs: list[TableDoc] = []
    for table in tables:
        columns = [r[1] for r in conn.execute(f'PRAGMA table_info("{table}")')]
        descriptions = _column_descriptions(db_id, table)
        parts = [f"table {table}"]
        for column in columns:
            desc = descriptions.get(column, "")
            parts.append(f"{column} {desc}".strip())
        docs.append(TableDoc(db_id=db_id, table=table, columns=columns, text=" ; ".join(parts)))
    return docs


def _build_fts(db_id: str, conn: sqlite3.Connection, docs: list[TableDoc]) -> int:
    """为每张表的文本列建伴生 FTS5 索引，返回写入的值条数。
    输入: db_id, 源库只读连接, docs
    输出: 写入 values_fts 的行数
    步骤:
      ├─ 1. 在 data/index_cache 下新建独立的 fts.sqlite（不污染只读数据集）
      ├─ 2. 每列采样 SAMPLE_CAP 行、去重、截断超长文本、最多留 VALUE_CAP 个值
      ├─ 3. 用 unicode61 分词写入 FTS5，支持大小写不敏感的前缀匹配
      └─ 4. 提交并返回总行数
    """
    fts_path = cache_dir() / f"{db_id}_fts.sqlite"
    if fts_path.exists():
        fts_path.unlink()
    fts = sqlite3.connect(fts_path)
    try:
        fts.execute(
            "CREATE VIRTUAL TABLE values_fts USING fts5("
            "table_name UNINDEXED, column_name UNINDEXED, value, tokenize='unicode61')"
        )
        rows: list[tuple[str, str, str]] = []
        for doc in docs:
            for column in _text_columns(conn, doc.table):
                sample = conn.execute(
                    f'SELECT "{column}" FROM "{doc.table}" WHERE "{column}" IS NOT NULL LIMIT {SAMPLE_CAP}'
                ).fetchall()
                values = {
                    str(v[0])[:MAX_VALUE_LEN]
                    for v in sample
                    if isinstance(v[0], (str, int, float)) and str(v[0]).strip()
                }
                for value in sorted(values)[:VALUE_CAP]:
                    rows.append((doc.table, column, value))
        fts.executemany("INSERT INTO values_fts VALUES (?,?,?)", rows)
        fts.commit()
        return len(rows)
    finally:
        fts.close()


def build_index(db_id: str, force: bool = False) -> IndexStats:
    """构建（或读取缓存）某个库的 BM25 语料与 FTS5 值索引。
    输入: db_id, force（True 时忽略缓存重建）
    输出: IndexStats
    步骤:
      ├─ 1. 缓存存在且未强制重建 → 直接读 json 返回统计
      ├─ 2. 否则只读打开源库，生成表文档
      ├─ 3. 建 FTS5 伴生索引
      └─ 4. 文档与统计一起写入 data/index_cache/<db>.json
    """
    started = time.monotonic()
    meta_path = cache_dir() / f"{db_id}.json"

    if meta_path.exists() and not force:
        payload = json.loads(meta_path.read_text())
        return IndexStats(
            db_id=db_id,
            tables=len(payload["docs"]),
            columns=sum(len(d["columns"]) for d in payload["docs"]),
            fts_rows=payload.get("fts_rows", 0),
            elapsed_ms=round((time.monotonic() - started) * 1000, 1),
        )

    db_file = data_root() / "dev_databases" / db_id / f"{db_id}.sqlite"
    if not db_file.is_file():
        raise ValueError(f"未知 db_id: {db_id}")

    conn = sqlite3.connect(f"file:{db_file}?mode=ro", uri=True)
    try:
        docs = _build_docs(db_id, conn)
        fts_rows = _build_fts(db_id, conn, docs)
    finally:
        conn.close()

    payload = {
        "db_id": db_id,
        "built_at": int(time.time()),
        "fts_rows": fts_rows,
        "docs": [asdict(d) for d in docs],
    }
    meta_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2))
    return IndexStats(
        db_id=db_id,
        tables=len(docs),
        columns=sum(len(d.columns) for d in docs),
        fts_rows=fts_rows,
        elapsed_ms=round((time.monotonic() - started) * 1000, 1),
    )


def build_all(force: bool = False) -> list[IndexStats]:
    """为 dev_databases 下所有库建索引，便于一次性离线预热。"""
    base = data_root() / "dev_databases"
    db_ids = sorted(p.name for p in base.iterdir() if (p / f"{p.name}.sqlite").is_file())
    return [build_index(db_id, force=force) for db_id in db_ids]


@lru_cache(maxsize=16)
def _cached_docs(db_id: str) -> tuple[TableDoc, ...]:
    """读取（必要时构建）文档缓存，并按 db_id 缓存到进程内存。"""
    meta_path = cache_dir() / f"{db_id}.json"
    if not meta_path.exists():
        build_index(db_id)
    payload = json.loads(meta_path.read_text())
    return tuple(TableDoc(**d) for d in payload["docs"])


def load_docs(db_id: str) -> list[TableDoc]:
    """拿到某库的表文档列表（带缓存）。"""
    return list(_cached_docs(db_id))


def bm25_search(db_id: str, query: str, top_k: int = 5) -> list[tuple[TableDoc, float]]:
    """用 BM25 给表打分排序。
    输入: db_id, query（自然语言问题）, top_k
    输出: [(TableDoc, score)]，按分数降序
    步骤:
      ├─ 1. 取该库全部表文档，统一分词
      ├─ 2. 用 BM25Okapi 算每个表的得分
      └─ 3. 过滤 0 分，截取前 top_k
    """
    docs = load_docs(db_id)
    if not docs:
        return []
    corpus = [tokenize(d.text) for d in docs]
    bm25 = BM25Okapi(corpus)
    scores = bm25.get_scores(tokenize(query))
    ranked = sorted(zip(docs, scores), key=lambda x: x[1], reverse=True)
    return [(doc, float(score)) for doc, score in ranked if score > 0][:top_k]


def fts_search(db_id: str, terms: list[str], limit: int = 20) -> list[dict]:
    """在伴生 FTS5 索引里查真实库值，用于把口语对齐到存储值。
    输入: db_id, terms（用户词）, limit
    输出: [{"table","column","value"}]
    步骤:
      ├─ 1. 每个词加 * 前缀，用 OR 连接（FTS5 查询语法）
      ├─ 2. 按 rank 排序取前 limit 行
      └─ 3. 任一词无解则整体返回空，交由上层 fallback 到 LIKE
    """
    fts_path = cache_dir() / f"{db_id}_fts.sqlite"
    if not fts_path.exists():
        build_index(db_id)
        fts_path = cache_dir() / f"{db_id}_fts.sqlite"
    query = " OR ".join(f'"{t}"*' for t in terms if t.strip())
    if not query:
        return []
    conn = sqlite3.connect(fts_path)
    try:
        rows = conn.execute(
            "SELECT table_name, column_name, value FROM values_fts "
            "WHERE values_fts MATCH ? ORDER BY rank LIMIT ?",
            (query, limit),
        ).fetchall()
    except sqlite3.Error:
        return []
    finally:
        conn.close()
    return [{"table": t, "column": c, "value": v} for t, c, v in rows]
