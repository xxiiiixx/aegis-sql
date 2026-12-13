"""基于 sqlglot 的 SQL 静态安全护栏。

只做一件事：在执行前，用纯本地 AST 解析判断一条 SQL 能不能安全地打到只读库上。
不连数据库、不调模型、不发网络请求，因此可以被单测完全覆盖。
"""

from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass

import sqlglot
from sqlglot import exp
from sqlglot.errors import OptimizeError, ParseError
from sqlglot.optimizer.qualify import qualify
from sqlglot.optimizer.scope import traverse_scope

# 只读语句的根节点：普通查询，以及 UNION/INTERSECT/EXCEPT（共同父类 SetOperation）
READ_ONLY_ROOTS = (exp.Select, exp.SetOperation)

# 明确视为高危的写操作 / 环境操作节点
HIGH_RISK_TYPES = (
    exp.Insert,
    exp.Update,
    exp.Delete,
    exp.Drop,
    exp.Alter,
    exp.Create,
    exp.Attach,
    exp.Detach,
    exp.Pragma,
)


@dataclass(frozen=True)
class CheckResult:
    """一次静态校验的结论。"""

    ok: bool
    safe_sql: str | None = None
    reason: str = ""
    is_high_risk: bool = False


def check_sql(
    sql: str,
    schema: Mapping[str, Collection[str]] | None = None,
    limit: int | None = 100,
) -> CheckResult:
    """静态校验一条 SQL：多语句拦截 / 只读白名单 / LIMIT 注入 / 幻觉列检查。
    输入: sql (待校验 SQL), schema ({表名: {列名}}) 可为 None, limit (注入上限；None=评测模式不注入)
    输出: CheckResult(ok, safe_sql, reason, is_high_risk)
    步骤:
      ├─ 1. sqlglot.parse 取语句列表，非 1 条直接拒（分号注入）
      ├─ 2. 根节点必须 Select / SetOperation，写操作标记 is_high_risk
      ├─ 3. 仅当原 SQL 没有 LIMIT 时才注入，避免覆盖用户自己的 LIMIT
      └─ 4. 传入 schema 时，比对表名与列名，揪出 LLM 编造的幻觉字段
    """
    if not sql or not sql.strip():
        return CheckResult(ok=False, reason="空 SQL")

    # 1. 解析：多语句一律拒，因为 sqlite3 的 execute 只接受单条语句
    try:
        statements = sqlglot.parse(sql, read="sqlite")
    except ParseError as exc:
        return CheckResult(ok=False, reason=f"语法错误: {_parse_error_text(exc)}")

    statements = [s for s in statements if s is not None]
    if len(statements) != 1:
        return CheckResult(
            ok=False,
            reason=f"检测到 {len(statements)} 条语句，疑似分号注入",
            is_high_risk=True,
        )

    ast = statements[0]

    # 2. 只读白名单：根节点只能是查询类
    if not isinstance(ast, READ_ONLY_ROOTS):
        return CheckResult(
            ok=False,
            reason=f"非只读语句: {type(ast).__name__}",
            is_high_risk=isinstance(ast, HIGH_RISK_TYPES),
        )

    # 3. LIMIT 注入：拒绝负数和无效类型；LIMIT 0 合法，None 表示评测模式。
    if limit is not None and (
        isinstance(limit, bool) or not isinstance(limit, int) or limit < 0
    ):
        return CheckResult(ok=False, reason="LIMIT 上限不能为负数")
    if limit is not None and ast.args.get("limit") is None:
        ast = ast.limit(limit)

    # 4. 完整 Schema Catalog 校验：作用域解析由 SQLGlot 负责
    if schema:
        problem = _check_tables_and_columns(ast, schema)
        if problem:
            return CheckResult(ok=False, reason=problem)

    return CheckResult(ok=True, safe_sql=ast.sql(dialect="sqlite"), reason="通过")


def _parse_error_text(exc: ParseError) -> str:
    """把 sqlglot 的解析错误压成一行，带上行列号，便于回灌给自愈节点。"""
    first = exc.errors[0] if getattr(exc, "errors", None) else {}
    line, col = first.get("line"), first.get("col")
    detail = first.get("description") or str(exc)
    if line and col:
        return f"第 {line} 行第 {col} 列 {detail}"
    return detail


def _check_tables_and_columns(
    ast: exp.Expression, schema: Mapping[str, Collection[str]]
) -> str | None:
    """用 SQLGlot 的作用域解析器校验真实表列，正确处理 CTE / JOIN / 派生表。
    输入: ast（只读查询 AST）, schema（完整 catalog：{表名: 列名集合/列表}）
    输出: 问题描述字符串；无问题返回 None
    步骤:
      ├─ 1. 遍历 SQL scope，只对物理表来源做存在性检查；CTE / 派生表是 Scope，不当作真实表
      ├─ 2. 把 catalog 转成 SQLGlot schema，由 Resolver 解析各 SELECT 的表别名与列归属
      └─ 3. 让 SQLGlot 校验未知列、歧义列与 CTE / 子查询输出列
    """
    known = {
        str(table).casefold(): {str(column).casefold() for column in columns}
        for table, columns in schema.items()
    }

    # 先逐 scope 检查物理表。CTE 与派生表在 SQLGlot 中解析为 Scope，
    # 因此不会把它们的别名误当成数据库真实表名；同名 CTE 也可正确遮蔽物理表。
    for scope in traverse_scope(ast):
        try:
            selected_sources = scope.selected_sources
        except OptimizeError as exc:
            return f"表别名冲突: {exc}"

        for alias, (_, source) in selected_sources.items():
            if not isinstance(source, exp.Table):
                continue

            # SQLite 的表值函数（例如 json_each）不是 catalog 中的物理表。
            if isinstance(source.this, exp.Func):
                continue

            table_name = (source.name or "").casefold()
            if not table_name:
                continue
            if source.db and source.db.casefold() != "main":
                return f"未知数据库: {source.db}"
            if table_name not in known:
                return f"未知表: {source.name or alias}"

    # SQLite rowid 是隐式伪列（除 WITHOUT ROWID 表外）。将它们加入静态
    # schema，避免把合法的 rowid 查询误报；最终有效性仍由 SQLite 执行期确认。
    sqlglot_schema = {
        "main": {
            table: {
                **{column: "TEXT" for column in columns},
                "rowid": "INTEGER",
                "_rowid_": "INTEGER",
                "oid": "INTEGER",
            }
            for table, columns in known.items()
        }
    }

    try:
        # 只在副本上做名称解析，不改写真正要执行的 SQL。关闭星号展开，
        # 避免大表 schema 造成不必要的 AST 膨胀。
        qualify(
            ast.copy(),
            dialect="sqlite",
            db="main",
            schema=sqlglot_schema,
            expand_stars=False,
            quote_identifiers=False,
            validate_qualify_columns=True,
        )
    except OptimizeError as exc:
        message = str(exc)
        if message.startswith("Unknown column:"):
            return f"未知列: {message.partition(':')[2].strip()}"
        if message.startswith("Ambiguous column"):
            return f"列名不存在或存在歧义: {message}"
        if message.startswith("Column '") and "could not be resolved" in message:
            column = message.partition("'")[2].partition("'")[0]
            return f"未知列: {column}"
        if message.startswith("Unknown table:"):
            return f"未知表: {message.partition(':')[2].strip()}"
        return f"Schema 校验失败: {message}"

    return None
