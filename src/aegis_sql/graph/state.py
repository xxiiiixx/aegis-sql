"""LangGraph 主图与子图的状态定义。

状态就是“图在节点之间传递的那份数据”；reducer 决定多个节点同时写同一字段时怎么合并。
"""

from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


class SQLCandidate(TypedDict, total=False):
    """一条候选 SQL 及其来源信息。用 TypedDict 而不是 dataclass，便于 checkpoint 序列化。"""

    strategy: str        # 生成策略：decompose / execution_plan / ...
    sql: str
    rationale: str       # 生成理由
    score: float
    valid: bool
    error: str | None


class AgentState(TypedDict, total=False):
    """主图状态。
    说明:
      ├─ messages 用 add_messages reducer（追加并按 id 去重）
      ├─ candidate_sqls 用 operator.add（多个 SQL Worker 并行写入需要归约合并）
      └─ 其余字段为普通覆盖语义（后写的节点覆盖前值）；schema_catalog 保存完整表列目录
    """

    messages: Annotated[list[AnyMessage], add_messages]

    db_id: str
    user_query: str
    rewritten_query: str
    evidence: str  # 题目自带的业务口径说明（BIRD 的 evidence 字段）   # 改写后的问题

    recalled_knowledge: list[str]  # 检索到的参考知识
    clarified_rules: list[str]    # 经过理解和整理后，可以用于 SQL 生成的明确规则

    linked_schema: str            # 保存与用户问题相关的数据库结构信息
    schema_catalog: dict[str, list[str]]  # 完整数据库表列目录，供 SQL Guard 校验
    value_hints: dict[str, list[str]]  # table.column -> 与问题相关的真实值提示

    candidate_sqls: Annotated[list[SQLCandidate], operator.add]
    selected_sql: str

    guardrail_passed: bool         # SQL 静态安全检查是否通过
    high_risk_reason: str | None   # 安全拒绝或需要审批的原因
    approval_required: bool        # 当前 SQL 是否必须经过人工审批
    sql_operation: str             # SELECT / INSERT / UPDATE / DELETE / 表 DDL
    hitl_approved: bool            # 人工审批结果（仅在带 approval_id 的 HITL 恢复后写入）
    pending_approval_sql: str      # 发起审批时冻结的 SQL
    pending_approval_db_id: str    # 发起审批时冻结的数据库
    approved_sql: str              # 审批通过后绑定的 SQL 原文
    approved_db_id: str            # 审批通过后绑定的数据库
    exec_result: dict[str, Any]
    exec_error: str | None
    retry_count: int

    insight_summary: str        # 保存对查询结果的自然语言总结
    echarts_option: dict[str, Any] | None  # 保存用于可视化的 ECharts 配置


class SchemaState(TypedDict, total=False):
    """Schema & Value RAG 子图的私有状态：中间噪声不污染主图 checkpoint。"""

    db_id: str
    question: str
    tables: list[str]
    value_hints: dict[str, list[str]]  # table.column -> 与问题相关的真实值提示
    linked_schema: str
    schema_catalog: dict[str, list[str]]
    debug: dict[str, Any]


def new_state(db_id: str, user_query: str, evidence: str = "") -> AgentState:
    """构造一次问答的初始状态，避免各调用方各自拼字典。
    输入: db_id（目标库）, user_query（用户原话）, evidence（业务口径说明，可空）
    输出: AgentState 初始值（候选列表为空、重试计数为 0）
    """
    return AgentState(
        db_id=db_id,
        user_query=user_query,
        rewritten_query=user_query.strip(),
        evidence=(evidence or "").strip(),
        recalled_knowledge=[],
        clarified_rules=[],
        linked_schema="",
        schema_catalog={},
        value_hints={},
        candidate_sqls=[],
        selected_sql="",
        guardrail_passed=False,
        high_risk_reason=None,
        approval_required=False,
        sql_operation="",
        hitl_approved=False,
        pending_approval_sql="",
        pending_approval_db_id="",
        approved_sql="",
        approved_db_id="",
        exec_result={},
        exec_error=None,
        retry_count=0,
        insight_summary="",
        echarts_option=None,
    )
