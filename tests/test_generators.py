"""3.3 多路 SQL 生成与优选的测试（全部用假模型，零 API 消耗）。"""

from pathlib import Path
from types import SimpleNamespace

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from aegis_sql.graph.builder import build_graph
from aegis_sql.graph.nodes.generators import (
    STRATEGIES,
    _preview,
    build_worker_prompt,
    extract_sql,
    fanout_sql_workers,
    make_selector,
)
from aegis_sql.graph.state import new_state

DATA_OK = Path("data/bird_mini_dev/minidev/MINIDEV/dev_tables.json").exists()


def test_extract_sql_handles_fences_and_plain_text():
    """模型回复带 markdown 围栏或解释文字时，都要能抠出 SQL。"""
    fenced = "\u0060\u0060\u0060sql\nSELECT 1\n\u0060\u0060\u0060"
    assert extract_sql(fenced) == "SELECT 1"
    assert extract_sql("SELECT 2;") == "SELECT 2"
    assert extract_sql("好的，SQL 如下：\nSELECT 3") .endswith("SELECT 3")


def test_fanout_creates_one_send_per_strategy():
    """条件边应为每种策略派生一个 Send，并带上 Worker 需要的上下文。"""
    state = {
        "db_id": "california_schools",
        "rewritten_query": "how many schools",
        "linked_schema": "TABLE schools(...)",
        "value_hints": {"schools.County": ["Los Angeles"]},
    }
    sends = fanout_sql_workers(state)
    assert len(sends) == len(STRATEGIES)
    assert {s.arg["strategy"] for s in sends} == set(STRATEGIES)
    assert all(s.arg["db_id"] == "california_schools" for s in sends)


async def test_selector_accepts_write_candidates_but_marks_them_for_approval():
    """Selector 可以选择用户明确要求的写 SQL，但必须标记审批且不做预执行。"""
    selector = make_selector(limit=100)
    good = await selector(
        {"candidate_sqls": [{"strategy": "a", "sql": "SELECT COUNT(*) FROM schools"}]}
    )
    assert good["guardrail_passed"] is True
    assert good["approval_required"] is False
    assert "LIMIT 100" in good["selected_sql"].upper()

    write = await selector(
        {"candidate_sqls": [{"strategy": "a", "sql": "DELETE FROM schools"}]}
    )
    assert write["guardrail_passed"] is True
    assert write["approval_required"] is True
    assert write["sql_operation"] == "DELETE"
    assert write["high_risk_reason"] is None

    blocked = await selector(
        {"candidate_sqls": [{"strategy": "a", "sql": "ATTACH DATABASE ':memory:' AS extra"}]}
    )
    assert blocked["guardrail_passed"] is False
    assert blocked["approval_required"] is False
    assert blocked["high_risk_reason"]


@pytest.mark.skipif(not DATA_OK, reason="BIRD 数据未下载")
async def test_graph_with_fake_llm_produces_candidates_and_selection():
    """接上假模型后，主图应跑出两条候选并选出合法 SQL。"""
    llm = GenericFakeChatModel(
        messages=iter(
            [
                AIMessage(content="SELECT COUNT(*) FROM schools"),
                AIMessage(content="SELECT COUNT(*) FROM satscores"),
                AIMessage(content='{"choice": "A", "reason": "两列结果更完整"}'),
                AIMessage(content="该库共有若干所学校。"),
            ]
        )
    )
    graph = build_graph(llm=llm)
    result = await graph.ainvoke(new_state("california_schools", "how many schools are there"))

    assert len(result["candidate_sqls"]) == 2
    assert result["selected_sql"]
    assert result["guardrail_passed"] is True
    assert "LIMIT" in result["selected_sql"].upper()
    assert result["linked_schema"].startswith("-- 可用表结构 --")

def test_worker_prompt_keeps_table_scope_for_value_hints():
    """Worker Prompt 必须保留 table.column，避免同名列的真实值混淆。"""
    state = {
        "db_id": "sample",
        "linked_schema": "TABLE students(name TEXT)\nTABLE teachers(name TEXT)",
        "value_hints": {
            "students.name": ["Alice"],
            "teachers.name": ["Taylor"],
        },
    }

    prompt = build_worker_prompt(state, "decompose")

    assert "students.name: ['Alice']" in prompt
    assert "teachers.name: ['Taylor']" in prompt
    assert "- name:" not in prompt
    assert "table.column 表示所属表和列" in prompt


def test_worker_prompt_includes_evidence_only_when_present():
    """有 evidence 时 Prompt 应带“业务口径”段；没有时不能出现空标题。"""
    base = {"db_id": "california_schools", "rewritten_query": "q", "linked_schema": "TABLE t(a)"}
    with_ev = build_worker_prompt({**base, "evidence": "rate = a / b * 100"}, "decompose")
    assert "-- 业务口径 --" in with_ev and "rate = a / b * 100" in with_ev
    without = build_worker_prompt({**base, "evidence": ""}, "decompose")
    assert "-- 业务口径 --" not in without


def test_fanout_carries_evidence_to_workers():
    """Send payload 必须把 evidence 带给每个 Worker。"""
    state = {
        "db_id": "california_schools",
        "rewritten_query": "q",
        "linked_schema": "",
        "value_hints": {"schools.County": ["Los Angeles"]},
        "evidence": "definition here",
    }
    sends = fanout_sql_workers(state)
    assert all(s.arg["evidence"] == "definition here" for s in sends)
    assert all(s.arg["value_hints"] == state["value_hints"] for s in sends)

class _CountingLLM:
    """记录裁判调用次数的最小假模型。"""

    def __init__(self, content: str):
        self.content = content
        self.calls = 0
        self.messages = []

    async def ainvoke(self, messages):
        self.calls += 1
        self.messages.append(messages)
        return AIMessage(content=self.content)


@pytest.mark.skipif(not DATA_OK, reason="BIRD 数据未下载")
async def test_selector_skips_judge_when_results_identical():
    """两候选结果一致时不调裁判（省钱），直接取第一条。"""
    llm = _CountingLLM('{"choice": "B"}')
    selector = make_selector(limit=100, llm=llm)
    out = await selector(
        {
            "db_id": "california_schools",
            "rewritten_query": "count schools",
            "candidate_sqls": [
                {"strategy": "decompose", "sql": "SELECT COUNT(*) FROM schools"},
                {"strategy": "execution_plan", "sql": "SELECT COUNT(*) AS n FROM schools"},
            ],
        }
    )
    assert llm.calls == 0
    assert out["selected_sql"]


@pytest.mark.skipif(not DATA_OK, reason="BIRD 数据未下载")
async def test_selector_uses_judge_when_results_differ():
    """结果不同时应调裁判，并按裁判的 choice 选择。"""
    llm = _CountingLLM('{"choice": "B", "reason": "更贴近问题"}')
    selector = make_selector(limit=100, llm=llm)
    out = await selector(
        {
            "db_id": "california_schools",
            "rewritten_query": "count rows",
            "candidate_sqls": [
                {"strategy": "decompose", "sql": "SELECT COUNT(*) FROM schools"},
                {"strategy": "execution_plan", "sql": "SELECT COUNT(*) FROM satscores"},
            ],
        }
    )
    assert llm.calls == 1
    assert "satscores" in out["selected_sql"]


@pytest.mark.skipif(not DATA_OK, reason="BIRD 数据未下载")
async def test_selector_falls_back_when_judge_output_invalid():
    """裁判输出不是合法 JSON 时，退回第一条合法候选，不抛错。"""
    llm = _CountingLLM("我觉得 B 更好")  # 不是 JSON
    selector = make_selector(limit=100, llm=llm)
    out = await selector(
        {
            "db_id": "california_schools",
            "rewritten_query": "count rows",
            "candidate_sqls": [
                {"strategy": "decompose", "sql": "SELECT COUNT(*) FROM schools"},
                {"strategy": "execution_plan", "sql": "SELECT COUNT(*) FROM satscores"},
            ],
        }
    )
    assert llm.calls == 1
    assert "schools" in out["selected_sql"]



async def test_selector_explicit_none_disables_limit_injection(monkeypatch):
    """显式传入 None 表示关闭 LIMIT 注入，且不读取生产默认配置。"""
    monkeypatch.setattr(
        "aegis_sql.graph.nodes.generators.get_settings",
        lambda: pytest.fail("explicit None must not load the default limit"),
    )
    selector = make_selector(limit=None)
    result = await selector(
        {"candidate_sqls": [{"strategy": "single", "sql": "SELECT 1"}]}
    )
    assert result["guardrail_passed"] is True
    assert "LIMIT" not in result["selected_sql"].upper()


async def test_selector_omitted_limit_uses_configured_default(monkeypatch):
    """不传 limit 时仍使用配置中的生产默认上限。"""
    monkeypatch.setattr(
        "aegis_sql.graph.nodes.generators.get_settings",
        lambda: SimpleNamespace(sql_hard_limit=37),
    )
    selector = make_selector()
    result = await selector(
        {"candidate_sqls": [{"strategy": "single", "sql": "SELECT 1"}]}
    )
    assert result["guardrail_passed"] is True
    assert result["selected_sql"].upper().endswith("LIMIT 37")


@pytest.mark.parametrize(
    ("eval_mode", "expected_limit"),
    [(True, None), (False, 100)],
)
def test_build_graph_passes_mode_specific_limit_to_selector(
    monkeypatch, eval_mode, expected_limit
):
    """Builder 必须把评测模式传给 Selector，生产模式继续使用配置上限。"""
    received = {}

    async def selector_node(state):
        return {}

    def fake_make_selector(*, limit, llm):
        received["limit"] = limit
        return selector_node

    monkeypatch.setattr("aegis_sql.graph.builder.make_selector", fake_make_selector)
    monkeypatch.setattr(
        "aegis_sql.graph.builder.get_settings",
        lambda: SimpleNamespace(sql_hard_limit=100),
    )

    build_graph(llm=object(), eval_mode=eval_mode, enable_rag=False)

    assert received["limit"] == expected_limit


async def test_selector_preserves_explicit_zero_limit():
    """limit=0 是显式配置，不能被默认 SQL_HARD_LIMIT 覆盖。"""
    selector = make_selector(limit=0)
    result = await selector(
        {"candidate_sqls": [{"strategy": "single", "sql": "SELECT 1"}]}
    )
    assert result["guardrail_passed"] is True
    assert result["selected_sql"].upper().endswith("LIMIT 0")


async def test_selector_uses_schema_catalog_to_reject_hallucinated_columns():
    """Selector 在选候选前就应使用完整 Schema Catalog 做列校验。"""
    selector = make_selector(limit=100)
    out = await selector(
        {
            "schema_catalog": {"schools": ["CDSCode", "School"]},
            "candidate_sqls": [
                {"strategy": "single", "sql": "SELECT s.not_real FROM schools AS s"}
            ],
        }
    )
    assert out["guardrail_passed"] is False
    assert "未知列" in out["high_risk_reason"]


async def test_selector_accepts_cte_and_derived_table_with_catalog():
    """Selector 必须接受合法 CTE/派生表输出列。"""
    selector = make_selector(limit=100)
    sql = (
        "WITH c AS (SELECT School AS school_name FROM schools) "
        "SELECT q.school_name FROM (SELECT school_name FROM c) AS q"
    )
    out = await selector(
        {
            "schema_catalog": {"schools": ["CDSCode", "School"]},
            "candidate_sqls": [{"strategy": "single", "sql": sql}],
        }
    )
    assert out["guardrail_passed"] is True

def _preview_result(
    rows, columns=("value",), *, truncated=False, ok=True, error=None, row_count=None
):
    return {
        "ok": ok,
        "rows": rows,
        "columns": list(columns),
        "row_count": len(rows) if row_count is None else row_count,
        "truncated": truncated,
        "error": error,
    }


async def _select_with_previews(monkeypatch, sql_a, sql_b, preview_a, preview_b):
    previews = {sql_a: preview_a, sql_b: preview_b}
    monkeypatch.setattr(
        "aegis_sql.graph.nodes.generators._preview",
        lambda db_id, sql: previews[sql],
    )
    llm = _CountingLLM('{"choice": "B", "reason": "test"}')
    selector = make_selector(limit=None, llm=llm)
    out = await selector(
        {
            "db_id": "sample_db",
            "candidate_sqls": [
                {"strategy": "a", "sql": sql_a},
                {"strategy": "b", "sql": sql_b},
            ],
        }
    )
    return out, llm


def test_preview_never_executes_write_candidates(monkeypatch):
    """Selector 的候选预览只读；写 SQL 只展示给 Judge，不会被执行。"""
    monkeypatch.setattr(
        "aegis_sql.graph.nodes.generators.execute_readonly_sql",
        lambda *args, **kwargs: pytest.fail("write preview must not reach SQLite"),
    )
    preview = _preview("custom_db", "DELETE FROM schools")
    assert preview["ok"] is False
    assert "不执行写操作预览" in preview["error"]


def test_preview_preserves_truncation_and_execution_error(monkeypatch):
    """Preview 必须保留 SQLite 的截断标记与执行错误。"""
    monkeypatch.setattr(
        "aegis_sql.graph.nodes.generators.execute_readonly_sql",
        lambda *args, **kwargs: {
            "ok": True,
            "columns": ["value"],
            "rows": [[1]],
            "row_count": 1,
            "truncated": True,
        },
    )
    preview = _preview("sample_db", "SELECT 1")
    assert preview["truncated"] is True
    assert preview["row_count"] == 1

    monkeypatch.setattr(
        "aegis_sql.graph.nodes.generators.execute_readonly_sql",
        lambda *args, **kwargs: {"ok": False, "error": "OperationalError: timeout"},
    )
    failed = _preview("sample_db", "SELECT 1")
    assert failed["ok"] is False
    assert failed["error"] == "OperationalError: timeout"
    assert failed["truncated"] is None


async def test_selector_calls_judge_when_output_columns_differ(monkeypatch):
    """即使行数据相同，输出列名不同也不能认定等价。"""
    out, llm = await _select_with_previews(
        monkeypatch,
        "SELECT 1 AS customer",
        "SELECT 1 AS account",
        _preview_result([[1]], columns=["customer"]),
        _preview_result([[1]], columns=["account"]),
    )
    assert llm.calls == 1
    assert out["selected_sql"] == "SELECT 1 AS account"


async def test_selector_calls_judge_when_identical_previews_are_truncated(monkeypatch):
    """两份截断预览即使完全相同，也不能证明完整结果等价。"""
    out, llm = await _select_with_previews(
        monkeypatch,
        "SELECT 1 AS value",
        "SELECT 1 AS value UNION ALL SELECT 2 AS value",
        _preview_result([[1]], truncated=True, row_count=200),
        _preview_result([[1]], truncated=True, row_count=200),
    )
    assert llm.calls == 1
    assert out["selected_sql"]


async def test_selector_calls_judge_when_row_counts_differ(monkeypatch):
    """完整结果的行数不同，必须进入 Judge。"""
    _, llm = await _select_with_previews(
        monkeypatch,
        "SELECT 1 AS value",
        "SELECT 1 AS value UNION ALL SELECT 2 AS value",
        _preview_result([[1]]),
        _preview_result([[1], [2]]),
    )
    assert llm.calls == 1


async def test_selector_preserves_order_for_ordered_queries(monkeypatch):
    """两条 SQL 都有 ORDER BY 时，必须按结果原顺序比较。"""
    sql_a = "SELECT 1 AS value UNION ALL SELECT 2 AS value ORDER BY value ASC"
    sql_b = "SELECT 1 AS value UNION ALL SELECT 2 AS value ORDER BY value DESC"
    _, llm = await _select_with_previews(
        monkeypatch,
        sql_a,
        sql_b,
        _preview_result([[1], [2]]),
        _preview_result([[2], [1]]),
    )
    assert llm.calls == 1


async def test_selector_calls_judge_when_only_one_query_has_order_by(monkeypatch):
    """一条 SQL 明确排序、另一条没有排序保证时，不能跳过 Judge。"""
    sql_a = "SELECT 1 AS value UNION ALL SELECT 2 AS value ORDER BY value ASC"
    sql_b = "SELECT 1 AS value UNION ALL SELECT 2 AS value"
    _, llm = await _select_with_previews(
        monkeypatch,
        sql_a,
        sql_b,
        _preview_result([[1], [2]]),
        _preview_result([[1], [2]]),
    )
    assert llm.calls == 1


async def test_selector_skips_judge_for_complete_ordered_equal_results(monkeypatch):
    """两条有 ORDER BY 的 SQL 产生相同有序完整结果时，可以跳过 Judge。"""
    sql_a = "SELECT 1 AS value UNION ALL SELECT 2 AS value ORDER BY value ASC"
    sql_b = "SELECT 2 AS value UNION ALL SELECT 1 AS value ORDER BY value ASC"
    _, llm = await _select_with_previews(
        monkeypatch,
        sql_a,
        sql_b,
        _preview_result([[1], [2]]),
        _preview_result([[1], [2]]),
    )
    assert llm.calls == 0


async def test_selector_skips_judge_for_complete_unordered_equal_results(monkeypatch):
    """无 ORDER BY 时，完整结果可按多重集合比较，顺序不同不影响等价。"""
    sql_a = "SELECT 1 AS value UNION ALL SELECT 2 AS value"
    sql_b = "SELECT 2 AS value UNION ALL SELECT 1 AS value"
    _, llm = await _select_with_previews(
        monkeypatch,
        sql_a,
        sql_b,
        _preview_result([[1], [2]]),
        _preview_result([[2], [1]]),
    )
    assert llm.calls == 0


async def test_selector_calls_judge_when_preview_execution_fails(monkeypatch):
    """任一预执行失败都不能直接选第一条并假定结果可比。"""
    sql_a = "SELECT 1 AS value"
    sql_b = "SELECT 2 AS value"
    out, llm = await _select_with_previews(
        monkeypatch,
        sql_a,
        sql_b,
        _preview_result([[1]]),
        _preview_result([], ok=False, error="OperationalError: timeout"),
    )
    assert llm.calls == 1
    assert out["selected_sql"] == sql_b
    prompt = str(llm.messages[0])
    assert "OperationalError: timeout" in prompt
    assert "输出列" in prompt
    assert "截断" in prompt


async def test_selector_requires_known_complete_row_count_to_skip_judge(monkeypatch):
    """缺少截断状态或行数元数据时，不能把两份预览当作完整结果。"""
    preview_a = _preview_result([[1]])
    preview_b = _preview_result([[1]])
    preview_b["truncated"] = None
    _, llm = await _select_with_previews(
        monkeypatch,
        "SELECT 1 AS value",
        "SELECT 1 AS value UNION ALL SELECT 1 AS value",
        preview_a,
        preview_b,
    )
    assert llm.calls == 1
