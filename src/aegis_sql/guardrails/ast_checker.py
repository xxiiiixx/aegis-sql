"""基于 sqlglot 的 SQL 静态安全护栏。

只做一件事：在执行前，用纯本地 AST 解析判断一条 SQL 能不能安全地打到只读库上。
不连数据库、不调模型、不发网络请求，因此可以被单测完全覆盖。
"""

from __future__ import annotations

from dataclasses import dataclass

import sqlglot
from sqlglot import exp
from sqlglot.errors import ParseError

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
    schema: dict[str, set[str]] | None = None,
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

    # 3. LIMIT 注入：拒绝无效上限；已有 LIMIT 保留原样；None 表示评测模式。
    if limit is not None and (
        isinstance(limit, bool) or not isinstance(limit, int) or limit < 1
    ):
        return CheckResult(ok=False, reason="LIMIT 上限必须为正整数")
    if limit is not None and ast.args.get("limit") is None:
        ast = ast.limit(limit)

    # 4. 表列存在性：只查“能确定归属”的列，避免把合法 SQL 误杀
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


def _check_tables_and_columns(ast: exp.Expression, schema: dict[str, set[str]]) -> str | None:
    """比对 AST 里引用的表与列是否存在于已知 schema。
    输入: ast (已解析且已注入 LIMIT 的语法树), schema ({表名: {列名}})
    输出: 问题描述字符串；无问题返回 None
    步骤:
      ├─ 1. 收集 CTE 别名，它们不是真实表，必须跳过
      ├─ 2. 校验 FROM/JOIN 里的真实表是否存在
      └─ 3. 收集 表别名 -> 表名 映射，逐个校验列是否属于该表
    """
    known = {name.lower(): {c.lower() for c in cols} for name, cols in schema.items()}

    cte_names = {
        cte.alias_or_name.lower() for cte in ast.find_all(exp.CTE) if cte.alias_or_name
    }
    # CTE 引用时也可能起别名（如外层 FROM cards96 c），这个别名会遮蔽真实表别名，
    # 必须记录下来，否则会把外层 c.n_cards 错判成 client.n_cards。
    cte_aliases: set[str] = set()
    for table in ast.find_all(exp.Table):
        if (table.name or "").lower() in cte_names:
            cte_aliases.add(table.alias_or_name.lower())

    # 同一个别名可能在 CTE 内外复用（如 CTE 里 JOIN client c、外层 cards96 c），
    # 所以别名 -> 表名必须是“一对多”，有歧义时宁可不判定，避免误杀合法 SQL。
    alias_to_tables: dict[str, set[str]] = {}
    referenced: list[str] = []
    for table in ast.find_all(exp.Table):
        name = (table.name or "").lower()
        if not name or name in cte_names:
            continue
        alias = (table.alias_or_name or name).lower()
        alias_to_tables.setdefault(alias, set()).add(name)
        alias_to_tables.setdefault(name, set()).add(name)
        referenced.append(name)

    missing = sorted({t for t in referenced if t not in known})
    if missing:
        return f"未知表: {', '.join(missing)}"

    # 所有真实表的列并集，用于校验没有表前缀的裸列
    all_columns = {c for t in referenced for c in known.get(t, set())}

    # CTE / 子查询会在外层产生“新列名”（AS 别名），它们不是库里的真实列，
    # 必须一并视为合法，否则合法的分层查询会被大面积误杀。
    derived_names = {
        (a.alias or "").lower() for a in ast.find_all(exp.Alias) if a.alias
    }
    for cte in ast.find_all(exp.CTE):
        for name in cte.alias_column_names or []:
            derived_names.add(name.lower())
    allowed_unqualified = all_columns | derived_names

    for column in ast.find_all(exp.Column):
        col = (column.name or "").lower()
        if col in ("", "*"):
            continue
        qualifier = (column.table or "").lower()
        if qualifier:
            if qualifier in cte_names or qualifier in cte_aliases:
                continue  # CTE 或其别名会遮蔽真实表，列集合无法静态得知
            tables = alias_to_tables.get(qualifier)
            if not tables or len(tables) != 1:
                continue  # 子查询别名或跨作用域重名，交由执行期报错
            table = next(iter(tables))
            if table not in known:
                continue
            if col not in known[table]:
                return f"未知列: {table}.{col}"
        else:
            if allowed_unqualified and col not in allowed_unqualified:
                return f"未知列: {col}"

    return None
