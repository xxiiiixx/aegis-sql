"""图状态与骨架的测试：reducer 合并、入口节点、可编译可恢复。"""

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from aegis_sql.graph.builder import build_graph, init_node
from aegis_sql.graph.state import AgentState, new_state


async def _schema_link_stub(state: AgentState) -> dict:
    """在图结构测试中隔离外部数据集读取，只验证主图编排。"""
    return {"linked_schema": "", "value_hints": {}}


def _build_offline_graph(monkeypatch, **kwargs):
    """用无 I/O 的 schema_link 节点构图，避免测试依赖本地 BIRD 数据。"""
    monkeypatch.setattr(
        "aegis_sql.graph.builder.make_schema_link_node",
        lambda **_: _schema_link_stub,
    )
    return build_graph(**kwargs)


def test_new_state_has_expected_defaults():
    """初始状态应是“空候选 + 零重试”，避免节点读到 None 崩掉。"""
    state = new_state("california_schools", "  how many schools?  ")
    assert state["db_id"] == "california_schools"
    assert state["rewritten_query"] == "how many schools?"
    assert state["candidate_sqls"] == []
    assert state["retry_count"] == 0
    assert state["guardrail_passed"] is False
    assert state["schema_catalog"] == {}


def test_init_node_trims_query_and_appends_message():
    """入口节点负责去空白并写入对话历史。"""
    out = init_node({"db_id": "x", "user_query": "  hello  "})
    assert out["rewritten_query"] == "hello"
    assert len(out["messages"]) == 1
    assert isinstance(out["messages"][0], HumanMessage)


async def test_graph_compiles_and_runs(monkeypatch):
    """主图应能编译并跑完；schema_link 用 stub 隔离 BIRD 数据依赖。"""
    graph = _build_offline_graph(monkeypatch)
    result = await graph.ainvoke(new_state("california_schools", "  test  "))
    assert result["rewritten_query"] == "test"
    assert len(result["messages"]) == 1


def test_candidate_sqls_reducer_merges_parallel_writes():
    """candidate_sqls 用 operator.add：两个节点各写一条，应合并成两条而不是互相覆盖。"""
    def worker_a(state: AgentState) -> dict:
        return {"candidate_sqls": [{"strategy": "a", "sql": "SELECT 1"}]}

    def worker_b(state: AgentState) -> dict:
        return {"candidate_sqls": [{"strategy": "b", "sql": "SELECT 2"}]}

    graph = StateGraph(AgentState)
    graph.add_node("a", worker_a)
    graph.add_node("b", worker_b)
    graph.add_edge(START, "a")
    graph.add_edge("a", "b")
    graph.add_edge("b", END)
    result = graph.compile().invoke(new_state("db", "q"))

    assert [c["strategy"] for c in result["candidate_sqls"]] == ["a", "b"]


def test_messages_reducer_appends():
    """messages 用 add_messages：多节点写消息应追加而不是覆盖。"""
    def ask(state: AgentState) -> dict:
        return {"messages": [HumanMessage(content="q")]}

    def answer(state: AgentState) -> dict:
        return {"messages": [AIMessage(content="a")]}

    graph = StateGraph(AgentState)
    graph.add_node("ask", ask)
    graph.add_node("answer", answer)
    graph.add_edge(START, "ask")
    graph.add_edge("ask", "answer")
    graph.add_edge("answer", END)
    result = graph.compile().invoke({})

    assert len(result["messages"]) == 2


async def test_graph_persists_with_checkpointer(monkeypatch):
    """挂 MemorySaver 后，同一 thread_id 应能读回状态（为 HITL/时间旅行铺路）。"""
    graph = _build_offline_graph(monkeypatch, checkpointer=MemorySaver())
    config = {"configurable": {"thread_id": "test-3.1"}}
    await graph.ainvoke(new_state("california_schools", "persist me"), config)

    snapshot = await graph.aget_state(config)
    assert snapshot.values["rewritten_query"] == "persist me"
