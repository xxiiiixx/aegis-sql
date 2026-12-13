"""SQLite Authorizer 的独立安全回归测试，不依赖 BIRD 数据集。"""

import sqlite3
from types import SimpleNamespace

import pytest

from aegis_sql.mcp_server import sqlite_server


@pytest.fixture
def readonly_db(tmp_path, monkeypatch):
    """创建临时数据库并替换 db_id 路径，隔离真实数据集依赖。"""
    db_path = tmp_path / "MINIDEV" / "dev_databases" / "test" / "test.sqlite"
    db_path.parent.mkdir(parents=True)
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


def test_write_allowlist_excludes_bird_databases_even_when_configured(
    readonly_db, monkeypatch
):
    """只有配置白名单中的自定义库可写；官方 BIRD ID 始终被拒绝。"""
    monkeypatch.setattr(
        sqlite_server,
        "_data_root",
        lambda: readonly_db.parents[2],
    )
    monkeypatch.setattr(
        sqlite_server,
        "get_settings",
        lambda: SimpleNamespace(sql_write_enabled_db_ids="custom_db,bird_db"),
    )
    monkeypatch.setattr(sqlite_server, "_db_path", lambda _db_id: readonly_db)
    monkeypatch.setattr(sqlite_server, "_dev_tables", lambda: {"bird_db": {}})

    assert sqlite_server.is_write_enabled_database("custom_db") is True
    assert sqlite_server.is_write_enabled_database("bird_db") is False
    assert sqlite_server.is_write_enabled_database("not_configured") is False


def test_approved_write_executes_dml_and_table_ddl_transactionally(
    readonly_db, monkeypatch
):
    """显式授权的数据库可执行 DML 与表 DDL，返回影响行数并提交事务。"""
    monkeypatch.setattr(sqlite_server, "_data_root", lambda: readonly_db.parents[2])
    monkeypatch.setattr(sqlite_server, "_dev_tables", dict)
    monkeypatch.setattr(sqlite_server, "is_write_enabled_database", lambda _db_id: True)

    inserted = sqlite_server.execute_approved_sql(
        "custom_db",
        "INSERT INTO schools (name, county) VALUES ('Gamma School', 'LA')",
        approved=True,
    )
    assert inserted["ok"] is True
    assert inserted["operation"] == "INSERT"
    assert inserted["affected_rows"] == 1

    updated = sqlite_server.execute_approved_sql(
        "custom_db",
        "UPDATE schools SET county = 'Changed' WHERE name = 'Gamma School'",
        approved=True,
    )
    assert updated["ok"] is True
    assert updated["affected_rows"] == 1

    deleted = sqlite_server.execute_approved_sql(
        "custom_db",
        "DELETE FROM schools WHERE name = 'Gamma School'",
        approved=True,
    )
    assert deleted["ok"] is True
    assert deleted["affected_rows"] == 1

    created = sqlite_server.execute_approved_sql(
        "custom_db",
        "CREATE TABLE injected (value TEXT)",
        approved=True,
    )
    assert created["ok"] is True
    assert created["operation"] == "CREATE TABLE"

    altered = sqlite_server.execute_approved_sql(
        "custom_db",
        "ALTER TABLE injected ADD COLUMN notes TEXT",
        approved=True,
    )
    assert altered["ok"] is True
    assert altered["operation"] == "ALTER TABLE"

    dropped = sqlite_server.execute_approved_sql(
        "custom_db",
        "DROP TABLE injected",
        approved=True,
    )
    assert dropped["ok"] is True
    assert dropped["operation"] == "DROP TABLE"

    with sqlite3.connect(readonly_db) as conn:
        assert conn.execute("SELECT COUNT(*) FROM schools").fetchone()[0] == 2
        assert conn.execute(
            "SELECT COUNT(*) FROM sqlite_master WHERE name = 'injected'"
        ).fetchone()[0] == 0


def test_approved_write_requires_explicit_approval(readonly_db, monkeypatch):
    """没有明确 approved=True 时，即使数据库在白名单也不能写。"""
    monkeypatch.setattr(sqlite_server, "is_write_enabled_database", lambda _db_id: True)
    result = sqlite_server.execute_approved_sql(
        "custom_db",
        "DELETE FROM schools",
        approved=False,
    )
    assert result["ok"] is False
    assert "未获得明确审批" in result["error"]


@pytest.mark.parametrize(
    "sql",
    [
        "ATTACH DATABASE ':memory:' AS extra",
        "PRAGMA query_only = OFF",
        "CREATE TEMP TABLE temp_data (id INTEGER)",
        "CREATE INDEX schools_idx ON schools (name)",
    ],
)
def test_approved_write_channel_still_denies_unsafe_or_unsupported_sql(
    readonly_db, monkeypatch, sql
):
    """审批写入通道仍硬拒绝环境操作、临时表与未授权 DDL 类型。"""
    monkeypatch.setattr(sqlite_server, "_data_root", lambda: readonly_db.parents[2])
    monkeypatch.setattr(sqlite_server, "_dev_tables", dict)
    monkeypatch.setattr(sqlite_server, "is_write_enabled_database", lambda _db_id: True)
    result = sqlite_server.execute_approved_sql(
        "custom_db", sql, approved=True
    )
    assert result["ok"] is False


@pytest.mark.parametrize(
    "sql",
    [
        "ATTACH DATABASE ':memory:' AS extra",
        "DETACH DATABASE main",
        "PRAGMA query_only = OFF",
        "CREATE TEMP TABLE temp_data (id INTEGER)",
        "CREATE INDEX schools_idx ON schools (name)",
        "CREATE VIRTUAL TABLE virtual_data USING fts5(value)",
    ],
)
def test_approved_authorizer_denies_environment_and_unsupported_actions(
    readonly_db, sql
):
    """审批写入 Authorizer 独立拒绝 ATTACH / PRAGMA / 临时对象与其他 DDL。"""
    with sqlite3.connect(readonly_db) as conn:
        conn.set_authorizer(sqlite_server._approved_write_authorizer)
        with pytest.raises(sqlite3.DatabaseError, match="not authorized"):
            conn.execute(sql)


def test_approved_authorizer_denies_detach_of_attached_database(readonly_db):
    """即使数据库已附加，审批写 Authorizer 也不允许 DETACH。"""
    with sqlite3.connect(readonly_db) as conn:
        conn.execute("ATTACH DATABASE ':memory:' AS extra")
        conn.set_authorizer(sqlite_server._approved_write_authorizer)
        with pytest.raises(sqlite3.DatabaseError, match="not authorized"):
            conn.execute("DETACH DATABASE extra")


def test_approved_authorizer_still_denies_load_extension(readonly_db):
    """可写 Authorizer 也不能通过 SQL 加载 SQLite 扩展。"""
    with sqlite3.connect(readonly_db) as conn:
        conn.set_authorizer(sqlite_server._approved_write_authorizer)
        with pytest.raises(sqlite3.DatabaseError, match="not authorized"):
            conn.execute("SELECT load_extension('untrusted_extension')")


def test_write_allowlist_rejects_symlink_outside_database_root(
    tmp_path, monkeypatch
):
    """写权限白名单不能借数据库文件 symlink 越出配置的数据目录。"""
    root = tmp_path / "MINIDEV"
    database_dir = root / "dev_databases" / "custom_db"
    database_dir.mkdir(parents=True)
    outside = tmp_path / "outside.sqlite"
    with sqlite3.connect(outside) as conn:
        conn.execute("CREATE TABLE t (id INTEGER)")
    (database_dir / "custom_db.sqlite").symlink_to(outside)

    monkeypatch.setattr(sqlite_server, "_data_root", lambda: root)
    monkeypatch.setattr(
        sqlite_server,
        "get_settings",
        lambda: SimpleNamespace(sql_write_enabled_db_ids="custom_db"),
    )
    monkeypatch.setattr(sqlite_server, "_dev_tables", dict)

    assert sqlite_server.is_write_enabled_database("custom_db") is False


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


def test_execute_respects_row_limit(readonly_db):
    """执行入口必须对返回行数应用硬上限。"""
    result = sqlite_server.execute_readonly_sql(
        "test", "SELECT name FROM schools ORDER BY id", max_rows=1
    )

    assert result["ok"] is True
    assert result["rows"] == [["Alpha School"]]
    assert result["row_count"] == 1
    assert result["truncated"] is True


@pytest.mark.parametrize("max_rows", [-1, 0, 10_001, True])
def test_execute_rejects_invalid_row_limits(readonly_db, max_rows):
    """负数、零、超大值和 bool 都不能绕过执行结果上限。"""
    result = sqlite_server.execute_readonly_sql(
        "test", "SELECT name FROM schools", max_rows=max_rows
    )

    assert result["ok"] is False
    assert "max_rows" in result["error"]


@pytest.mark.parametrize("limit", [-1, 0, 101, True])
def test_sample_values_rejects_invalid_limits(readonly_db, limit):
    """采样工具也必须拒绝 SQLite 中代表无限制的负 LIMIT。"""
    with pytest.raises(ValueError, match="limit must be between"):
        sqlite_server.sample_table_values("test", "schools", ["name"], limit=limit)


def test_sample_values_respects_limit(readonly_db):
    """有效采样上限仍按每列生效。"""
    result = sqlite_server.sample_table_values("test", "schools", ["name"], limit=1)

    assert len(result["values"]["name"]) == 1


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
