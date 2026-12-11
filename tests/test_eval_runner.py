"""4.1 评测引擎的单元测试：EX 归一化、金标执行、Token 统计。"""

import json
import pathlib
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "evals"))

import eval_runner as er

DATA_OK = pathlib.Path("data/bird_mini_dev/minidev/MINIDEV/dev_tables.json").exists()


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
    """分层抽样：数量正确、覆盖全部库、同 seed 可复现。"""
    rows = [json.loads(l) for l in er.QUESTIONS.read_text().splitlines()]
    a = er.stratified_sample(rows, n=60, seed=0)
    b = er.stratified_sample(rows, n=60, seed=0)
    assert len(a) == 60
    assert {r["db_id"] for r in a} == {r["db_id"] for r in rows}
    assert [r["question_id"] for r in a] == [r["question_id"] for r in b]


def test_configs_cover_four_groups():
    """消融配置必须四组齐全，且 G0 关闭 RAG/多路/自愈。"""
    assert set(er.CONFIGS) == {"G0", "G1", "G2", "G3"}
    assert er.CONFIGS["G0"]["enable_rag"] is False
    assert er.CONFIGS["G3"]["enable_multi"] is True
