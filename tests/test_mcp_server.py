"""FastMCP SQLite 服务端的测试。

数据相关用例按需跳过；配置、路径校验和 MCP 工具发现始终在离线 CI 运行。
"""

from types import SimpleNamespace

import pytest
from fastmcp import Client

from aegis_sql.mcp_server import sqlite_server
from aegis_sql.mcp_server.sqlite_server import (
    _data_root,
    execute_readonly_sql,
    get_database_schema,
    mcp,
    sample_table_values,
)

DATA_OK = (_data_root() / "dev_tables.json").exists()

DB = "california_schools"


@pytest.mark.integration
@pytest.mark.bird
@pytest.mark.skipif(not DATA_OK, reason="BIRD Mini-Dev 数据未下载")
def test_schema_returns_tables_and_columns():
    """结构工具应返回表、列类型，并带上人工列说明。"""
    schema = get_database_schema(DB)
    assert schema["db_id"] == DB
    assert set(schema["tables"]) >= {"schools", "frpm", "satscores"}
    school_cols = {c["name"]: c for c in schema["tables"]["schools"]["columns"]}
    assert "CDSCode" in school_cols
    assert school_cols["CDSCode"]["type"].lower().startswith(("text", "varchar", "int"))


def test_schema_rejects_traversal_db_id():
    """db_id 只允许白名单字符，路径穿越必须被拒。"""
    with pytest.raises(ValueError):
        get_database_schema("../../etc")
    with pytest.raises(ValueError):
        get_database_schema("no_such_db")


@pytest.mark.integration
@pytest.mark.bird
@pytest.mark.skipif(not DATA_OK, reason="BIRD Mini-Dev 数据未下载")
def test_sample_values_matches_case_insensitive():
    """采样工具应能把口语词对上库里的真实值（大小写不敏感）。"""
    result = sample_table_values(DB, "schools", ["County"], query_terms=["los angeles"])
    assert result["values"]["County"]
    assert all("los angeles" in str(v).lower() for v in result["values"]["County"])


@pytest.mark.integration
@pytest.mark.bird
@pytest.mark.skipif(not DATA_OK, reason="BIRD Mini-Dev 数据未下载")
def test_execute_readonly_returns_rows():
    """正常查询返回列名与数据行。"""
    result = execute_readonly_sql(DB, "SELECT COUNT(*) AS n FROM schools")
    assert result["ok"] is True
    assert result["columns"] == ["n"]
    assert result["row_count"] == 1


@pytest.mark.integration
@pytest.mark.bird
@pytest.mark.skipif(not DATA_OK, reason="BIRD Mini-Dev 数据未下载")
def test_execute_rejects_write():
    """写操作在只读连接上必须失败。"""
    result = execute_readonly_sql(DB, "DELETE FROM schools")
    assert result["ok"] is False
    assert "readonly" in result["error"].lower()


@pytest.mark.integration
@pytest.mark.bird
@pytest.mark.skipif(not DATA_OK, reason="BIRD Mini-Dev 数据未下载")
def test_execute_respects_row_limit():
    """超过 max_rows 时截断并打标记。"""
    result = execute_readonly_sql(DB, "SELECT * FROM schools", max_rows=1)
    assert result["ok"] is True
    assert result["row_count"] == 1
    assert result["truncated"] is True


@pytest.mark.integration
@pytest.mark.bird
@pytest.mark.skipif(not DATA_OK, reason="BIRD Mini-Dev 数据未下载")
def test_execute_timeout_interrupts():
    """笛卡尔积级别的慢查询必须在超时后被中断，而不是拖住服务。"""
    slow = (
        "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM c WHERE x < 100000000) "
        "SELECT COUNT(*) FROM c"
    )
    result = execute_readonly_sql(DB, slow, timeout_sec=0.05)
    assert result["ok"] is False
    assert "interrupt" in result["error"].lower()


async def test_mcp_client_lists_three_tools():
    """通过 MCP 协议层验证三个工具都能被客户端发现。"""
    async with Client(mcp) as client:
        names = {tool.name for tool in await client.list_tools()}
        assert {"get_database_schema", "sample_table_values", "execute_readonly_sql"} <= names
        assert "execute_approved_sql" not in names


@pytest.mark.integration
@pytest.mark.bird
@pytest.mark.skipif(not DATA_OK, reason="BIRD Mini-Dev 数据未下载")
async def test_mcp_client_calls_readonly_tool():
    """验证 MCP 客户端能调用只读查询工具并拿到结构化结果。"""
    async with Client(mcp) as client:
        result = await client.call_tool(
            "execute_readonly_sql",
            {"db_id": DB, "sql": "SELECT COUNT(*) AS n FROM schools"},
        )
        payload = result.data if isinstance(result.data, dict) else result.structured_content
        assert payload["ok"] is True



def test_data_root_uses_shared_settings(monkeypatch, tmp_path):
    """MCP 与 RAG 必须从同一个 Settings 读取 AEGIS_DATA_DIR。"""
    monkeypatch.setattr(
        sqlite_server,
        "get_settings",
        lambda: SimpleNamespace(aegis_data_dir=str(tmp_path)),
    )
    assert sqlite_server._data_root() == (
        tmp_path / "minidev" / "MINIDEV"
    ).resolve()
