"""4.1 评测引擎的单元测试：EX 归一化、金标执行、Token 统计。"""

import importlib.util
import sys
from pathlib import Path

import pytest


def _load_eval_runner():
    """按文件路径加载评测脚本，不要求 evals/ 成为 Python package。"""
    path = Path(__file__).resolve().parents[1] / "evals" / "eval_runner.py"
    spec = importlib.util.spec_from_file_location("aegis_eval_runner", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"无法加载评测脚本: {path}")

    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


er = _load_eval_runner()
DATA_OK = Path("data/bird_mini_dev/minidev/MINIDEV/dev_tables.json").exists()


def test_normalize_value_rounds_float_only():
    assert er.normalize_value(0.904907975460123) == 0.9049
    assert er.normalize_value("abc") == "abc"
    assert er.normalize_value(3) == 3


def test_ex_tolerates_float_tail_difference():
    """金标 0.9049079754601227 与预测 0.904907975460123 应视为一致（四舍五入 4 位）。"""
    assert er.execution_accuracy([[0.904907975460123]], [[0.9049079754601227]]) is True


def test_ex_ignores_row_order_but_not_row_count():
    assert er.execution_accuracy([["b"], ["a"]], [["a"], ["b"]]) is True
    assert er.execution_accuracy([["a"]], [["a"], ["b"]]) is False


def test_strict_ex_rejects_truncated_prediction():
    """截断结果即使当前返回行相同，也不能算作 Strict EX 正确。"""
    scores = er.score_execution(
        {"ok": True, "rows": [[1]], "truncated": True},
        [[1]],
    )
    assert scores == {"strict_ex": False, "complete_ex": None}


def test_complete_prediction_is_counted_in_both_ex_metrics():
    """明确标记未截断的成功结果，参与 Strict EX 与 Complete EX。"""
    scores = er.score_execution(
        {"ok": True, "rows": [], "truncated": False},
        [],
    )
    assert scores == {"strict_ex": True, "complete_ex": True}


def test_failed_prediction_does_not_match_empty_gold_result():
    """预测 SQL 执行失败时，即使 Gold 也是空集，也不能误判为正确。"""
    scores = er.score_execution(
        {"ok": False, "rows": [], "error": "no such column: missing"},
        [],
    )
    assert scores == {"strict_ex": False, "complete_ex": False}


def test_successful_prediction_with_unknown_truncation_is_not_complete():
    """执行成功但缺少 truncated 元数据时，不参与任何完整结果比较。"""
    scores = er.score_execution({"ok": True, "rows": [[1]]}, [[1]])
    assert scores == {"strict_ex": False, "complete_ex": None}


def test_execution_metrics_use_explicit_denominators():
    """Strict EX 保留全样本分母；Complete EX 排除截断与 Gold 执行失败样本。"""
    metrics = er.execution_metrics(
        [
            {"ex": True, "complete_ex": True, "pred_truncated": False},
            {"ex": False, "complete_ex": None, "pred_truncated": True},
            {"ex": False, "complete_ex": False, "pred_truncated": None},
            {"ex": False, "complete_ex": None, "pred_truncated": False},
        ]
    )
    assert metrics == {
        "strict_ex": 0.25,
        "complete_ex": 0.5,
        "complete_questions": 2,
        "truncated_count": 1,
        "truncation_rate": 0.25,
    }


@pytest.mark.integration
@pytest.mark.bird
@pytest.mark.skipif(not DATA_OK, reason="BIRD 数据未下载")
def test_run_gold_executes_and_reports_errors():
    rows, error = er.run_gold("california_schools", "SELECT COUNT(*) FROM schools")
    assert error is None and rows and rows[0][0] > 0

    rows, error = er.run_gold("california_schools", "SELECT nope FROM schools")
    assert rows is None and error


async def test_token_counter_reads_llm_output():
    """回调应能从 llm_output.token_usage 累加 token。"""

    class Resp:
        def __init__(self) -> None:
            self.llm_output = {"token_usage": {"prompt_tokens": 11, "completion_tokens": 7}}

    counter = er.TokenCounter()
    await counter.on_llm_end(Resp())
    assert counter.prompt_tokens == 11
    assert counter.completion_tokens == 7


def test_stratified_sample_covers_all_dbs_and_size():
    """分层抽样用内存样本测试，不依赖下载 BIRD 题库。"""
    rows = [
        {"question_id": f"{db_id}-{index}", "db_id": db_id}
        for db_id in ("db_a", "db_b", "db_c")
        for index in range(4)
    ]
    a = er.stratified_sample(rows, n=6, seed=0)
    b = er.stratified_sample(rows, n=6, seed=0)
    assert len(a) == 6
    assert {row["db_id"] for row in a} == {"db_a", "db_b", "db_c"}
    assert [row["question_id"] for row in a] == [row["question_id"] for row in b]


def test_configs_cover_four_groups():
    """消融配置必须四组齐全，且 G0 关闭 RAG/多路/自愈。"""
    assert set(er.CONFIGS) == {"G0", "G1", "G2", "G3"}
    assert er.CONFIGS["G0"]["enable_rag"] is False
    assert er.CONFIGS["G3"]["enable_multi"] is True
