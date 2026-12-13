"""Shared SQL result normalization tests."""

from aegis_sql.sql_results import normalize_rows, normalize_value


def test_normalize_value_rounds_floats_only():
    assert normalize_value(0.904907975460123) == 0.9049
    assert normalize_value("abc") == "abc"
    assert normalize_value(3) == 3
    assert normalize_value(None) is None


def test_normalize_rows_ignores_order_but_preserves_duplicates():
    assert normalize_rows([["b"], ["a"], ["a"]]) == [["a"], ["a"], ["b"]]


def test_normalize_rows_rounds_floats_without_mutating_input():
    rows = [[0.904907975460123], ["unchanged"]]
    assert normalize_rows(rows) == [[0.9049], ["unchanged"]]
    assert rows[0][0] == 0.904907975460123
