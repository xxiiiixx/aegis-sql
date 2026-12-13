"""基于 sqlglot 的 SQL 静态安全护栏。

只做一件事：在执行前，用纯本地 AST 解析判断 SQL 是否可直接只读执行，或是否属于可审批的受限写操作。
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

# 需要人工审批的写操作；只支持 DML 与普通表结构变更。
WRITE_TYPES = (exp.Insert, exp.Update, exp.Delete, exp.Create, exp.Drop, exp.Alter)

# 无论是否审批都不能执行的数据库环境操作。
ALWAYS_DENIED_TYPES = (exp.Attach, exp.Detach, exp.Pragma)
HIGH_RISK_TYPES = (*WRITE_TYPES, *ALWAYS_DENIED_TYPES)


def _write_operation(ast: exp.Expression) -> str | None:
    """只识别允许进入审批的写操作；其余管理语句保持硬拒绝。"""
    operation = None
    if isinstance(ast, exp.Insert):
        operation = "INSERT"
    elif isinstance(ast, exp.Update):
        operation = "UPDATE"
    elif isinstance(ast, exp.Delete):
        operation = "DELETE"
    elif isinstance(ast, exp.Create):
        target = ast.this.this if isinstance(ast.this, exp.Schema) else ast.this
        normalized_sql = ast.sql(dialect="sqlite").lstrip().upper()
        is_temp = (
            ast.args.get("temporary")
            or normalized_sql.startswith(("CREATE TEMP TABLE", "CREATE TEMPORARY TABLE"))
            or (isinstance(target, exp.Table) and (target.db or "").casefold() == "temp")
        )
        if str(ast.args.get("kind", "")).upper() == "TABLE" and not is_temp:
            operation = "CREATE TABLE"
    elif isinstance(ast, exp.Drop):
        if str(ast.args.get("kind", "")).upper() == "TABLE":
            operation = "DROP TABLE"
    elif isinstance(ast, exp.Alter) and str(ast.args.get("kind", "")).upper() == "TABLE":
        operation = "ALTER TABLE"

    target = ast.this.this if isinstance(ast.this, exp.Schema) else ast.this
    target_name = (
        target.name
        if isinstance(target, (exp.Table, exp.Identifier))
        else ""
    )
    if operation and str(target_name).casefold().startswith("sqlite_"):
        return None
    return operation


@dataclass(frozen=True)
class CheckResult:
    """一次静态校验的结论。"""

    ok: bool
    safe_sql: str | None = None
    reason: str = ""
    is_high_risk: bool = False
    requires_approval: bool = False
    operation: str = ""


def check_sql(
    sql: str,
    schema: Mapping[str, Collection[str]] | None = None,
    limit: int | None = 100,
    *,
    allow_writes: bool = False,
) -> CheckResult:
    """静态校验 SQL：单语句、操作类型、LIMIT 注入与表列校验。
    输入: sql, schema（完整表列目录，可空）, limit（查询上限；None=不注入）, allow_writes（是否识别审批写操作）
    输出: CheckResult；写操作必须带 requires_approval，环境管理语句始终拒绝
    步骤:
      ├─ 1. sqlglot.parse 取语句列表，非 1 条直接拒（分号注入）
      ├─ 2. SELECT 直接通过；DML / 表 DDL 只有 allow_writes=True 才能进入审批
      ├─ 3. ATTACH / DETACH / PRAGMA 和其他管理语句始终拒绝
      ├─ 4. 仅对 SELECT 注入 LIMIT，不改写写操作
      └─ 5. 查询按完整 Schema Catalog 检查表列；写操作检查目标表与目标列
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

    # 2. SELECT 自动通过；允许的写操作必须进入人工审批。
    if isinstance(ast, READ_ONLY_ROOTS):
        operation = "SELECT"
        requires_approval = False
    else:
        operation = _write_operation(ast)
        if operation:
            requires_approval = True
            if not allow_writes:
                return CheckResult(
                    ok=False,
                    reason=f"{operation} 需要人工审批",
                    is_high_risk=True,
                    requires_approval=True,
                    operation=operation,
                )
        else:
            return CheckResult(
                ok=False,
                reason=f"禁止的 SQL 操作: {type(ast).__name__}",
                is_high_risk=isinstance(ast, HIGH_RISK_TYPES),
                operation=type(ast).__name__.upper(),
            )

    # 3. LIMIT 注入只针对 SELECT；写操作不注入 LIMIT。
    if operation == "SELECT":
        if limit is not None and (
            isinstance(limit, bool) or not isinstance(limit, int) or limit < 0
        ):
            return CheckResult(ok=False, reason="LIMIT 上限不能为负数")
        if limit is not None and ast.args.get("limit") is None:
            ast = ast.limit(limit)

    # 4. 查询完整校验作用域；写操作至少校验目标表和目标列。
    if schema:
        problem = (
            _check_tables_and_columns(ast, schema)
            if operation == "SELECT"
            else _check_write_target(ast, schema, operation)
        )
        if problem:
            return CheckResult(ok=False, reason=problem, is_high_risk=requires_approval)

    return CheckResult(
        ok=True,
        safe_sql=ast.sql(dialect="sqlite"),
        reason="需要人工审批" if requires_approval else "通过",
        is_high_risk=requires_approval,
        requires_approval=requires_approval,
        operation=operation,
    )


def _check_write_target(
    ast: exp.Expression,
    schema: Mapping[str, Collection[str]],
    operation: str,
) -> str | None:
    """检查写操作的目标表与显式目标列，避免把不存在的目标交给审批人。
    输入: ast（写操作 AST）, schema（完整表列目录）, operation（已识别操作类型）
    输出: 问题描述；无问题返回 None
    """
    known = {
        str(table).casefold(): {str(column).casefold() for column in columns}
        for table, columns in schema.items()
    }
    target = ast.this
    target_columns = []

    # INSERT INTO table(col1, col2) 的目标列保存在 Schema 节点中。
    if isinstance(target, exp.Schema):
        target_columns = list(target.expressions)
        target = target.this

    if isinstance(target, exp.Table):
        table_name = (target.name or "").casefold()
        if operation != "CREATE TABLE" and table_name not in known:
            return f"未知表: {target.name}"
        if operation == "INSERT" and not target_columns:
            target_columns = list(ast.args.get("columns") or [])
        elif operation == "UPDATE":
            target_columns = [
                assignment.this
                for assignment in ast.args.get("expressions") or []
                if isinstance(assignment, exp.EQ)
            ]

        if operation != "CREATE TABLE":
            columns = known.get(table_name, set())
            unknown = [
                column.name
                for column in target_columns
                if getattr(column, "name", "")
                and column.name.casefold() not in columns
            ]
            if unknown:
                return f"未知列: {', '.join(unknown)}"

    # INSERT ... SELECT / CREATE TABLE ... AS SELECT 的来源查询仍按完整 Catalog 校验。
    source_query = ast.args.get("expression")
    if isinstance(source_query, exp.Expression) and source_query.find(exp.Select):
        return _check_tables_and_columns(source_query, schema)
    return None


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
