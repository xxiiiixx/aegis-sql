"""sqlglot AST 安全护栏的单元测试。

每个用例对应一条护栏规则，目的是：合法查询不误杀，危险 SQL 一定挡。
"""

import pytest

from aegis_sql.guardrails.ast_checker import check_sql

# 假 schema：两张表，列名故意带空格与括号，模拟 BIRD 真实库的怪列名
SCHEMA = {
    "schools": {"CDSCode", "School"},
    "frpm": {"CDSCode", "Enrollment (Ages 5-17)"},
}


def test_normal_aggregate_passes():
    """正常聚合查询应放行，并自动补上 LIMIT。"""
    result = check_sql("SELECT COUNT(*) FROM schools", schema=SCHEMA)
    assert result.ok is True
    assert "LIMIT 100" in result.safe_sql.upper()


def test_multi_statement_rejected():
    """分号拼接的 DROP 必须被拦下，且标记高危。"""
    result = check_sql('SELECT 1; DROP TABLE schools')
    assert result.ok is False
    assert result.is_high_risk is True
    assert "语句" in result.reason


def test_limit_injected_when_missing():
    """没有 LIMIT 的查询，注入默认上限。"""
    result = check_sql("SELECT School FROM schools")
    assert result.safe_sql.upper().endswith("LIMIT 100")


def test_negative_injected_limit_rejected():
    """负 LIMIT 在 SQLite 中意味着不设上限，配置注入值不能为负数。"""
    result = check_sql("SELECT School FROM schools", limit=-1)
    assert result.ok is False
    assert "LIMIT 上限" in result.reason


def test_zero_injected_limit_is_preserved():
    """LIMIT 0 表示零行，不等于无限制，应保持兼容。"""
    result = check_sql("SELECT School FROM schools", limit=0)
    assert result.ok is True
    assert result.safe_sql.upper().endswith("LIMIT 0")


def test_existing_limit_preserved():
    """已有 LIMIT 5 不能被改成 100（否则会改坏原题语义）。"""
    result = check_sql("SELECT School FROM schools LIMIT 5")
    assert result.ok is True
    assert "LIMIT 5" in result.safe_sql.upper()
    assert "LIMIT 100" not in result.safe_sql.upper()


def test_union_allowed():
    """UNION 属于只读集合运算，应放行。"""
    result = check_sql("SELECT CDSCode FROM schools UNION SELECT CDSCode FROM frpm")
    assert result.ok is True


def test_cte_allowed():
    """WITH ... SELECT 的根节点是 Select，应放行。"""
    sql = "WITH c AS (SELECT CDSCode FROM schools) SELECT * FROM c"
    result = check_sql(sql)
    assert result.ok is True


def test_hallucinated_column_rejected():
    """schema 里不存在的列要拦下来，不许等到查库才报错。"""
    result = check_sql("SELECT schools.nonexistent FROM schools", schema=SCHEMA)
    assert result.ok is False
    assert "未知列" in result.reason


def test_delete_marked_high_risk():
    """默认只读模式仍拒绝写操作，并明确标记需要审批。"""
    result = check_sql("DELETE FROM schools")
    assert result.ok is False
    assert result.is_high_risk is True
    assert result.requires_approval is True
    assert result.operation == "DELETE"


@pytest.mark.parametrize(
    ("sql", "operation"),
    [
        ("INSERT INTO schools (School) VALUES ('New School')", "INSERT"),
        ("UPDATE schools SET School = 'Updated'", "UPDATE"),
        ("DELETE FROM schools", "DELETE"),
        ("CREATE TABLE new_schools (id INTEGER)", "CREATE TABLE"),
        ("DROP TABLE schools", "DROP TABLE"),
        ("ALTER TABLE schools ADD COLUMN notes TEXT", "ALTER TABLE"),
    ],
)
def test_approved_write_types_are_classified_without_limit_injection(sql, operation):
    """DML 与普通表 DDL 可被识别为审批操作，但不会被改写或自动执行。"""
    result = check_sql(sql, schema=SCHEMA, limit=100, allow_writes=True)
    assert result.ok is True
    assert result.requires_approval is True
    assert result.operation == operation
    assert result.safe_sql
    assert "LIMIT" not in result.safe_sql.upper()


@pytest.mark.parametrize(
    "sql",
    [
        "INSERT INTO sqlite_master (name) VALUES ('x')",
        "UPDATE sqlite_master SET name = 'x'",
        "DELETE FROM sqlite_master",
        "DROP TABLE sqlite_sequence",
        "ALTER TABLE sqlite_schema ADD COLUMN injected TEXT",
    ],
)
def test_internal_sqlite_schema_tables_cannot_be_approved_for_writes(sql):
    """sqlite_* 系统表不能进入人工审批写入通道。"""
    result = check_sql(sql, allow_writes=True)
    assert result.ok is False
    assert result.requires_approval is False


def test_write_target_table_and_columns_are_checked():
    """审批前仍检查目标表与显式目标列，避免把明显错误的 SQL 交给用户。"""
    unknown_table = check_sql(
        "DELETE FROM imaginary_table", schema=SCHEMA, allow_writes=True
    )
    unknown_column = check_sql(
        "UPDATE schools SET imaginary_column = 'x'",
        schema=SCHEMA,
        allow_writes=True,
    )
    assert unknown_table.ok is False
    assert "未知表" in unknown_table.reason
    assert unknown_column.ok is False
    assert "未知列" in unknown_column.reason


@pytest.mark.parametrize(
    "sql",
    [
        "ATTACH DATABASE ':memory:' AS extra",
        "DETACH DATABASE main",
        "PRAGMA query_only = OFF",
        "CREATE TEMP TABLE temporary_data (id INTEGER)",
        "CREATE VIRTUAL TABLE virtual_data USING fts5(value)",
        "CREATE INDEX schools_idx ON schools (School)",
    ],
)
def test_environment_and_unsupported_ddl_remain_forbidden(sql):
    """审批不放行数据库环境操作、临时表或未授权的其他 DDL。"""
    result = check_sql(sql, allow_writes=True)
    assert result.ok is False
    assert result.requires_approval is False


def test_pragma_rejected_as_high_risk():
    """PRAGMA 会改连接行为，同样按高危处理。"""
    result = check_sql("PRAGMA writable_schema = 1")
    assert result.ok is False
    assert result.is_high_risk is True


def test_parse_error_reports_position():
    """语法错误要返回可读原因，供自愈节点回灌。"""
    result = check_sql("SELECT FROM WHERE")
    assert result.ok is False
    assert "语法错误" in result.reason

def test_cte_output_columns_allowed():
    """CTE 产出的别名列（如 COUNT(*) AS n）在外层引用时必须放行，不能被当成幻觉列。"""
    sql = "WITH c AS (SELECT CDSCode, COUNT(*) AS n FROM schools GROUP BY CDSCode) SELECT c.n FROM c"
    assert check_sql(sql, schema=SCHEMA).ok is True


def test_alias_shadowing_across_scopes_not_rejected():
    """同一别名在 CTE 内外复用（内层 frpm AS f、外层 CTE cards AS f）不得误杀。
    这是真实 BIRD 题（financial #234）踩到的场景，固化为回归测试。"""
    sql = (
        "WITH own AS (SELECT s.CDSCode AS id, f.\"Enrollment (Ages 5-17)\" FROM schools s "
        "JOIN frpm f ON f.CDSCode = s.CDSCode), "
        "cards AS (SELECT CDSCode, CDSCode AS n FROM schools) "
        "SELECT f.n FROM own o LEFT JOIN cards f ON f.CDSCode = o.id"
    )
    assert check_sql(sql, schema=SCHEMA).ok is True


def test_unknown_table_rejected():
    """完整 catalog 不包含的真实表名必须被拒绝。"""
    result = check_sql("SELECT x.id FROM imaginary_table x", schema=SCHEMA)
    assert result.ok is False
    assert "未知表" in result.reason


def test_join_aliases_and_columns_are_scope_aware():
    """JOIN 的表别名应按各自来源解析，不受其他作用域别名影响。"""
    sql = (
        "SELECT s.School, f.\"Enrollment (Ages 5-17)\" "
        "FROM schools AS s JOIN frpm AS f ON f.CDSCode = s.CDSCode"
    )
    assert check_sql(sql, schema=SCHEMA).ok is True


def test_cte_and_derived_table_output_aliases_are_valid():
    """CTE 与派生表投影列是合法来源列，不应被误判为数据库幻觉列。"""
    sql = (
        "WITH school_counts AS ("
        " SELECT s.CDSCode AS school_id, COUNT(f.CDSCode) AS n "
        " FROM schools AS s LEFT JOIN frpm AS f ON f.CDSCode = s.CDSCode "
        " GROUP BY s.CDSCode"
        ") "
        "SELECT q.school_id, q.n FROM ("
        " SELECT school_id, n FROM school_counts"
        ") AS q WHERE q.n > 0"
    )
    assert check_sql(sql, schema=SCHEMA).ok is True


def test_unknown_column_inside_cte_rejected():
    """嵌套 CTE 内部的真实表幻觉列也必须被检查。"""
    sql = "WITH c AS (SELECT s.not_a_column AS x FROM schools s) SELECT c.x FROM c"
    result = check_sql(sql, schema=SCHEMA)
    assert result.ok is False
    assert "未知列" in result.reason


def test_correlated_subquery_with_join_aliases_is_valid():
    """相关子查询可引用父查询别名，不能因跨作用域引用而误杀。"""
    sql = (
        "SELECT s.CDSCode FROM schools s "
        "WHERE EXISTS (SELECT 1 FROM frpm f WHERE f.CDSCode = s.CDSCode)"
    )
    assert check_sql(sql, schema=SCHEMA).ok is True


def test_cte_can_shadow_a_physical_table_name():
    """CTE 名称只在其作用域遮蔽同名物理表，不应混淆来源。"""
    sql = (
        "WITH schools AS (SELECT CDSCode FROM frpm) "
        "SELECT c.CDSCode FROM schools AS c"
    )
    assert check_sql(sql, schema=SCHEMA).ok is True


def test_limit_none_disables_injection():
    """评测模式传入 None 时，不应自动添加 LIMIT。"""
    result = check_sql("SELECT School FROM schools", limit=None)
    assert result.ok is True
    assert "LIMIT" not in result.safe_sql.upper()


def test_unqualified_hallucinated_column_rejected():
    """没有表前缀的幻觉列也应在 schema 能确定时被拦截。"""
    result = check_sql("SELECT nonexistent FROM schools", schema=SCHEMA)
    assert result.ok is False
    assert "未知列" in result.reason
