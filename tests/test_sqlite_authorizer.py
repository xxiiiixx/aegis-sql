"""SQLite Authorizer 的独立安全回归测试，不依赖 BIRD 数据集。"""

import sqlite3

import pytest

from aegis_sql.mcp_server import sqlite_server


@pytest.fixture
def readonly_db(tmp_path, monkeypatch):
    """创建临时数据库并替换 db_id 路径，隔离真实数据集依赖。"""
    db_path = tmp_path / "sample.sqlite"
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "CREATE TABLE schools (id INTEGER PRIMARY KEY, name TEXT, county TEXT)"
        )
        conn.executemany(
            "INSERT INTO schools (name, county) VALUES (?, ?)",
            [("Alpha School", "Los Angeles"), ("Beta School", "Orange")],
        )

    monkeypatch.setattr(sqlite_server, "_db_path", lambda _db_id: db_path)
    return db_path


def test_allows_select_functions_and_recursive_cte(readonly_db):
    """普通查询、内置函数和递归 CTE 应正常执行。"""
    result = sqlite_server.execute_readonly_sql(
        "test",
        """
        WITH RECURSIVE numbers(n) AS (
            VALUES (1)
            UNION ALL
            SELECT n + 1 FROM numbers WHERE n < 3
        )
        SELECT lower('AEGIS') AS normalized, sum(n) AS total
        FROM numbers
        """,
    )

    assert result["ok"] is True
    assert result["columns"] == ["normalized", "total"]
    assert result["rows"] == [["aegis", 6]]


@pytest.mark.parametrize(
    "sql",
    [
        "INSERT INTO schools (name, county) VALUES ('Gamma', 'LA')",
        "UPDATE schools SET county = 'Changed'",
        "DELETE FROM schools",
        "CREATE TABLE injected (value TEXT)",
        "ALTER TABLE schools ADD COLUMN injected TEXT",
        "DROP TABLE schools",
        "CREATE TEMP TABLE injected_temp (value TEXT)",
    ],
)
def test_denies_write_and_schema_changes(readonly_db, sql):
    """DML 和 DDL 都应在 SQLite 执行前被 Authorizer 拒绝。"""
    result = sqlite_server.execute_readonly_sql("test", sql)

    assert result["ok"] is False
    assert "not authorized" in result["error"].lower()

    with sqlite3.connect(readonly_db) as conn:
        assert conn.execute("SELECT COUNT(*) FROM schools").fetchone()[0] == 2
        assert conn.execute(
            "SELECT COUNT(*) FROM sqlite_master WHERE name = 'injected'"
        ).fetchone()[0] == 0


@pytest.mark.parametrize(
    "sql",
    [
        "ATTACH DATABASE ':memory:' AS extra",
        "DETACH DATABASE main",
        "PRAGMA query_only = OFF",
        "PRAGMA table_info(schools)",
    ],
)
def test_denies_attach_detach_and_pragma(readonly_db, sql):
    """数据库挂载、卸载和 PRAGMA 都不属于 Agent 查询权限。"""
    result = sqlite_server.execute_readonly_sql("test", sql)

    assert result["ok"] is False
    assert "not authorized" in result["error"].lower()


def test_denies_load_extension(readonly_db):
    """即使 load_extension 函数可见，也不能由 SQL 主动加载扩展。"""
    result = sqlite_server.execute_readonly_sql(
        "test", "SELECT load_extension('untrusted_extension')"
    )

    assert result["ok"] is False
    assert "not authorized" in result["error"].lower()


def test_schema_and_value_helpers_keep_working(readonly_db, monkeypatch):
    """Authorizer 只绑定 SQL 执行入口，不影响内部 Schema/Value 读取。"""
    monkeypatch.setattr(sqlite_server, "_foreign_keys_from_dev_tables", lambda _db_id: {})
    monkeypatch.setattr(sqlite_server, "_column_descriptions", lambda _db_id, _table: {})

    schema = sqlite_server.get_database_schema("test")
    assert "schools" in schema["tables"]
    assert {column["name"] for column in schema["tables"]["schools"]["columns"]} >= {
        "id",
        "name",
        "county",
    }

    values = sqlite_server.sample_table_values("test", "schools", ["county"])
    assert set(values["values"]["county"]) == {"Los Angeles", "Orange"}
