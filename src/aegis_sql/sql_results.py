"""Shared normalization for comparing SQLite query result sets."""

from __future__ import annotations

from typing import Any


def normalize_value(value: Any) -> Any:
    """Round floating-point values to four decimal places; leave other values unchanged."""
    return round(value, 4) if isinstance(value, float) else value


def normalize_rows(rows: list[list[Any]]) -> list[list[Any]]:
    """Normalize rows and sort them for order-independent result-set comparison."""
    normalized = [[normalize_value(value) for value in row] for row in rows]
    return sorted(normalized, key=repr)
