"""sqlglot AST 安全护栏的单元测试。

每个用例对应一条护栏规则，目的是：合法查询不误杀，危险 SQL 一定挡。
"""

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
    """写操作必须拒绝并标记高危。"""
    result = check_sql("DELETE FROM schools")
    assert result.ok is False
    assert result.is_high_risk is True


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
        "WITH own AS (SELECT s.CDSCode AS id, f.Enrollment FROM schools s "
        "JOIN frpm f ON f.CDSCode = s.CDSCode), "
        "cards AS (SELECT CDSCode, CDSCode AS n FROM schools) "
        "SELECT f.n FROM own o LEFT JOIN cards f ON f.CDSCode = o.id"
    )
    assert check_sql(sql, schema=SCHEMA).ok is True
