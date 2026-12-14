"""Shared BIRD dataset parsing and path validation tests."""

import json

import pytest

from aegis_sql.dataset import (
    discover_databases,
    foreign_key_adjacency,
    foreign_keys_by_table,
    load_dev_tables,
    minidev_root,
    read_column_descriptions,
    read_text_with_fallback,
    sqlite_database_path,
)


def test_minidev_root_resolves_configured_data_directory(tmp_path):
    assert minidev_root(tmp_path) == (tmp_path / "minidev" / "MINIDEV").resolve()


def test_sqlite_database_path_validates_identifier_and_file(tmp_path):
    root = tmp_path / "MINIDEV"
    database = root / "dev_databases" / "sample_db" / "sample_db.sqlite"
    database.parent.mkdir(parents=True)
    database.touch()

    assert sqlite_database_path(root, "sample_db") == database
    with pytest.raises(ValueError, match="非法 db_id"):
        sqlite_database_path(root, "../sample_db")
    with pytest.raises(ValueError, match="未知 db_id"):
        sqlite_database_path(root, "missing_db")


def test_discover_databases_returns_sorted_ids_with_matching_sqlite_files(tmp_path):
    root = tmp_path / "MINIDEV"
    database_root = root / "dev_databases"

    for db_id in ("zebra_custom", "california_schools"):
        database = database_root / db_id / f"{db_id}.sqlite"
        database.parent.mkdir(parents=True)
        database.touch()

    missing_file = database_root / "missing_database"
    missing_file.mkdir(parents=True)

    invalid_id = database_root / "not-a-valid-id"
    invalid_id.mkdir(parents=True)
    (invalid_id / "not-a-valid-id.sqlite").touch()

    assert discover_databases(root) == ["california_schools", "zebra_custom"]


def test_discover_databases_returns_empty_when_database_directory_is_missing(tmp_path):
    assert discover_databases(tmp_path / "missing") == []


def test_read_text_with_fallback_handles_bird_cp1252_bytes(tmp_path):
    path = tmp_path / "description.csv"
    path.write_bytes(b"original_column_name,column_description\nName,Caf\xe9\n")

    assert "Café" in read_text_with_fallback(path)
    assert read_column_descriptions(path) == {"Name": "Café"}


def test_read_text_with_fallback_handles_latin1_only_bytes(tmp_path):
    path = tmp_path / "description.csv"
    path.write_bytes(b"original_column_name,column_description\nName,A\x81B\n")

    assert read_text_with_fallback(path).endswith("Name,A\x81B\n")


def test_read_column_descriptions_returns_empty_for_missing_file(tmp_path):
    assert read_column_descriptions(tmp_path / "missing.csv") == {}


def test_dev_tables_helpers_share_foreign_key_metadata(tmp_path):
    meta = {
        "db_id": "sample_db",
        "table_names_original": ["accounts", "branches", "account_history"],
        "column_names_original": [
            [0, "branch_id"],
            [1, "id"],
            [2, "account_id"],
            [0, "id"],
        ],
        "foreign_keys": [[0, 1], [2, 3]],
    }
    (tmp_path / "dev_tables.json").write_text(json.dumps([meta]))

    loaded = load_dev_tables(tmp_path)
    assert loaded["sample_db"] == meta
    assert foreign_keys_by_table(loaded["sample_db"]) == {
        "accounts": [{"from": "accounts.branch_id", "to": "branches.id"}],
        "account_history": [
            {"from": "account_history.account_id", "to": "accounts.id"}
        ],
    }
    assert foreign_key_adjacency(loaded["sample_db"]) == {
        "accounts": {"branches", "account_history"},
        "branches": {"accounts"},
        "account_history": {"accounts"},
    }


def test_foreign_key_helpers_handle_missing_database_metadata():
    assert foreign_keys_by_table(None) == {}
    assert foreign_key_adjacency(None) == {}
