"""离线索引（BM25 语料 + FTS5 值索引）的测试。"""

import sqlite3

import pytest

from aegis_sql.rag import indexer
from aegis_sql.rag.indexer import (
    _read_text_with_fallback,
    bm25_search,
    build_index,
    cache_dir,
    data_root,
    fts_search,
    load_docs,
)

DATA_OK = (data_root() / "dev_tables.json").exists()
DB = "california_schools"


@pytest.mark.integration
@pytest.mark.bird
@pytest.mark.skipif(not DATA_OK, reason="BIRD 数据未下载")
def test_build_index_produces_docs_and_cache():
    """构建后应有表文档、缓存文件与统计。"""
    stats = build_index(DB, force=True)
    assert stats.tables >= 3
    assert stats.columns > 0
    assert stats.fts_rows > 0
    assert (cache_dir() / f"{DB}.json").exists()

    docs = load_docs(DB)
    assert {d.table for d in docs} >= {"schools", "frpm", "satscores"}
    assert any("CDSCode" in d.text for d in docs)


@pytest.mark.integration
@pytest.mark.bird
@pytest.mark.skipif(not DATA_OK, reason="BIRD 数据未下载")
def test_bm25_search_ranks_relevant_tables():
    """SAT 相关提问应把 satscores 排进前三。"""
    build_index(DB)
    ranked = [doc.table for doc, _ in bm25_search(DB, "average SAT score of schools in the district", 3)]
    assert "satscores" in ranked


@pytest.mark.integration
@pytest.mark.bird
@pytest.mark.skipif(not DATA_OK, reason="BIRD 数据未下载")
def test_fts_search_finds_real_values():
    """FTS5 应能查到库里真实存在的值，而不是编造的。"""
    build_index(DB)
    hits = fts_search(DB, ["Los Angeles"], limit=5)
    assert hits
    assert any("Los Angeles" in h["value"] for h in hits)


@pytest.mark.integration
@pytest.mark.bird
@pytest.mark.skipif(not DATA_OK, reason="BIRD 数据未下载")
def test_cache_is_reused_without_force():
    """二次构建应命中缓存：不重建 FTS 文件，返回同样统计。"""
    first = build_index(DB, force=True)
    fts_file = cache_dir() / f"{DB}_fts.sqlite"
    mtime = fts_file.stat().st_mtime_ns
    second = build_index(DB)
    assert second.tables == first.tables
    assert fts_file.stat().st_mtime_ns == mtime


def test_unknown_db_raises():
    """不存在的库应报错，而不是静默产出空索引。"""
    with pytest.raises(ValueError):
        build_index("no_such_db", force=True)


@pytest.mark.parametrize("invalid_db_id", ["", "../outside", "Bad-Name"])
@pytest.mark.parametrize("entrypoint", ["build_index", "load_docs", "fts_search"])
def test_indexer_entrypoints_validate_db_id_before_cache_access(
    monkeypatch, invalid_db_id, entrypoint
):
    """非法 db_id 必须在缓存目录访问前被拒绝，包括空 FTS 查询。"""

    def unexpected_cache_dir():
        pytest.fail("invalid db_id must be rejected before cache path access")

    monkeypatch.setattr(indexer, "cache_dir", unexpected_cache_dir)

    with pytest.raises(ValueError, match="非法 db_id"):
        if entrypoint == "build_index":
            indexer.build_index(invalid_db_id)
        elif entrypoint == "load_docs":
            indexer.load_docs(invalid_db_id)
        else:
            indexer.fts_search(invalid_db_id, [])


def test_csv_reader_falls_back_on_non_utf8(tmp_path):
    """BIRD 的 CSV 混有 Windows-1252 字节，解码必须回退而不是抛错。"""
    bad = tmp_path / "bad.csv"
    bad.write_bytes(b"original_column_name,column_description\nA,B\x95C\n")
    text = _read_text_with_fallback(bad)
    assert "original_column_name" in text
    assert "\x95" not in text



def _stub_index_build(monkeypatch, tmp_path):
    cache = tmp_path / "index_cache"
    cache.mkdir()
    source_db = tmp_path / "source.sqlite"
    sqlite3.connect(source_db).close()
    current = {"table": "before"}
    calls = {"fts": 0}

    monkeypatch.setattr(indexer, "cache_dir", lambda: cache)
    monkeypatch.setattr(indexer, "data_root", lambda: tmp_path)
    monkeypatch.setattr(indexer, "sqlite_database_path", lambda *_: source_db)

    def build_docs(db_id, conn):
        return [
            indexer.TableDoc(
                db_id=db_id,
                table=current["table"],
                columns=["id"],
                text=current["table"],
            )
        ]

    def build_fts(db_id, conn, docs):
        calls["fts"] += 1
        fts_path = cache / f"{db_id}_fts.sqlite"
        if fts_path.exists():
            fts_path.unlink()
        fts = sqlite3.connect(fts_path)
        try:
            fts.execute(
                "CREATE VIRTUAL TABLE values_fts USING fts5("
                "table_name UNINDEXED, column_name UNINDEXED, value)"
            )
            fts.execute(
                "INSERT INTO values_fts VALUES (?,?,?)",
                (docs[0].table, "name", docs[0].table),
            )
            fts.commit()
        finally:
            fts.close()
        return 1

    monkeypatch.setattr(indexer, "_build_docs", build_docs)
    monkeypatch.setattr(indexer, "_build_fts", build_fts)
    indexer._cached_docs.cache_clear()
    return cache, current, calls


def test_force_rebuild_invalidates_cached_docs(monkeypatch, tmp_path):
    """强制重建后，进程内 LRU 不应继续返回旧表文档。"""
    _, current, _ = _stub_index_build(monkeypatch, tmp_path)
    try:
        indexer.build_index("sample", force=True)
        assert indexer.load_docs("sample")[0].table == "before"

        current["table"] = "after"
        indexer.build_index("sample", force=True)

        assert indexer.load_docs("sample")[0].table == "after"
    finally:
        indexer._cached_docs.cache_clear()


def test_missing_fts_sidecar_is_rebuilt_with_metadata_cache(monkeypatch, tmp_path):
    """元数据仍在但 FTS5 文件丢失时，应重建伴生索引而非返回空结果。"""
    cache, _, calls = _stub_index_build(monkeypatch, tmp_path)
    try:
        indexer.build_index("sample", force=True)
        fts_path = cache / "sample_fts.sqlite"
        assert fts_path.exists()
        fts_path.unlink()

        hits = indexer.fts_search("sample", ["before"])

        assert calls["fts"] == 2
        assert hits == [{"table": "before", "column": "name", "value": "before"}]
    finally:
        indexer._cached_docs.cache_clear()



def test_fts_search_empty_query_does_not_build_index(monkeypatch, tmp_path):
    """空词表或零结果上限应直接返回，不触发昂贵的离线索引构建。"""
    monkeypatch.setattr(indexer, "cache_dir", lambda: tmp_path)

    def unexpected_build(db_id):
        pytest.fail("empty FTS query must not build the index")

    monkeypatch.setattr(indexer, "build_index", unexpected_build)
    assert indexer.fts_search("sample", []) == []
    assert indexer.fts_search("sample", ["   "]) == []
    assert indexer.fts_search("sample", ["before"], limit=0) == []
