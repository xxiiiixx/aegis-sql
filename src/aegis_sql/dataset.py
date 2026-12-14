"""Shared BIRD Mini-Dev dataset paths and metadata parsing."""

from __future__ import annotations

import csv
import io
import json
import re
from pathlib import Path

DB_ID_RE = re.compile(r"^[a-z0-9_]+$")


def minidev_root(data_dir: str | Path) -> Path:
    """Return the BIRD Mini-Dev MINIDEV directory below a configured data directory."""
    return Path(data_dir).resolve() / "minidev" / "MINIDEV"


def validate_db_id(db_id: str) -> str:
    """Validate a BIRD database identifier before using it in a filesystem path."""
    if not DB_ID_RE.fullmatch(db_id or ""):
        raise ValueError(f"非法 db_id: {db_id!r}")
    return db_id


def sqlite_database_path(root: Path, db_id: str) -> Path:
    """Resolve an existing database file under a Mini-Dev root."""
    validate_db_id(db_id)
    path = root / "dev_databases" / db_id / f"{db_id}.sqlite"
    if not path.is_file():
        raise ValueError(f"未知 db_id: {db_id}")
    return path


def discover_databases(root: Path) -> list[str]:
    """Discover available SQLite databases without opening or modifying their contents.
    Input: root (BIRD Mini-Dev root containing dev_databases/)
    Output: sorted database IDs whose matching SQLite file exists
    Steps:
      ├─ 1. Return an empty list when dev_databases/ is absent
      ├─ 2. Keep only directories with a valid database ID
      └─ 3. Require <db_id>/<db_id>.sqlite before returning the ID
    """
    database_root = root / "dev_databases"
    if not database_root.is_dir():
        return []

    databases = []
    for directory in database_root.iterdir():
        if not directory.is_dir() or not DB_ID_RE.fullmatch(directory.name):
            continue
        if (directory / f"{directory.name}.sqlite").is_file():
            databases.append(directory.name)

    return sorted(databases)


def read_text_with_fallback(path: Path) -> str:
    """Decode BIRD CSV text using UTF-8-BOM, CP1252, then Latin-1."""
    raw = path.read_bytes()
    for encoding in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def read_column_descriptions(path: Path) -> dict[str, str]:
    """Read BIRD's original-column-name to human-description mapping."""
    if not path.is_file():
        return {}

    rows = csv.DictReader(io.StringIO(read_text_with_fallback(path)))
    return {
        (row.get("original_column_name") or "").strip(): (
            row.get("column_description") or ""
        ).strip()
        for row in rows
        if (row.get("original_column_name") or "").strip()
    }


def load_dev_tables(root: Path) -> dict[str, dict]:
    """Load dev_tables.json indexed by database ID."""
    raw = json.loads((root / "dev_tables.json").read_text())
    return {item["db_id"]: item for item in raw}


def _foreign_key_endpoints(meta: dict):
    """Yield source/target table and column names from BIRD's column indexes."""
    table_names: list[str] = meta["table_names_original"]
    columns: list[list] = meta["column_names_original"]

    for from_idx, to_idx in meta.get("foreign_keys", []):
        source_table, source_column = columns[from_idx]
        target_table, target_column = columns[to_idx]
        yield (
            table_names[source_table] if source_table >= 0 else None,
            source_column,
            table_names[target_table] if target_table >= 0 else None,
            target_column,
        )


def foreign_keys_by_table(meta: dict | None) -> dict[str, list[dict]]:
    """Convert BIRD's column-index foreign keys to table-qualified column pairs."""
    if not meta:
        return {}

    mapping: dict[str, list[dict]] = {}
    for source_table, source_column, target_table, target_column in _foreign_key_endpoints(meta):
        if not source_table or not source_column or not target_table or not target_column:
            continue
        source = f"{source_table}.{source_column}"
        target = f"{target_table}.{target_column}"
        mapping.setdefault(source.split(".")[0], []).append(
            {"from": source, "to": target}
        )
    return mapping


def foreign_key_adjacency(meta: dict | None) -> dict[str, set[str]]:
    """Convert the same BIRD foreign-key metadata to an undirected table graph."""
    if not meta:
        return {}

    adjacency: dict[str, set[str]] = {}
    for source, _, target, _ in _foreign_key_endpoints(meta):
        if not source or not target or source == target:
            continue
        adjacency.setdefault(source, set()).add(target)
        adjacency.setdefault(target, set()).add(source)
    return adjacency
