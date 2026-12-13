# AegisSQL：系统设计与实现状态

> 最近核对：2026-12-13，基于 GitHub main 分支。本文区分**当前已实现**与**未来规划**；依赖已声明不代表功能已经接入。

## 1. 项目定位

AegisSQL 是一个以 BIRD Mini-Dev 为主要实验基准的 Text-to-SQL 研究原型。它尝试把自然语言问题转换成 SQLite 查询，并通过 Schema 检索、SQL 生成、静态安全检查、只读执行、自愈和结果摘要形成一条可测试的 Agent 流程。

当前重点是验证 Agent 与检索/执行算法，不是已经完成的企业级 Web 产品。FastAPI、SSE、Langfuse 和 Next.js 目前属于后续规划。

## 2. 当前实现状态

| 模块 | 当前实现 | 边界 / 未完成项 |
|---|---|---|
| 配置 | config.py 使用 Pydantic Settings 读取 .env 和环境变量 | get_settings() 有进程内缓存；改环境变量后需重启进程或清缓存 |
| Schema RAG | BM25、可选向量召回、RRF、外键扩展；主图同时保留完整表列 Catalog | 向量检索需要配置 Embedding 并构建索引 |
| Value RAG | SQLite FTS5 值索引与查询词匹配 | 提示按 table.column 聚合，避免跨表同名列混淆 |
| SQL 生成 | LangGraph Send 派生 decompose 与 execution_plan 两个 Worker | Selector 的候选等价比较仍需加强 |
| SQL Guard | SQLGlot AST 只读语句检查、LIMIT 注入、作用域感知的表列校验 | Selector 与 Guard 均使用完整 Schema Catalog；CTE / JOIN / 派生表由 SQLGlot Scope Resolver 解析 |
| SQLite 执行 | mode=ro、超时 Progress Handler、行数截断、SQLite Authorizer | Authorizer 只为 execute_readonly_sql() 安装；其他元数据 helper 仍通过只读连接访问 |
| 自愈 | 执行失败后 Reflection，随后固定回到 Guard | 执行成功但返回零行时作为合法结果进入 Insight |
| HITL | 图内 interrupt() 与批准/拒绝状态路由 | 没有 FastAPI resume 接口或 UI；批准不能解除 Authorizer 对写操作的拒绝 |
| Insight | LLM 生成文字摘要；按结果形状生成简单 ECharts 柱状图配置 | 没有前端负责渲染 |
| 持久化 | open_memory() 封装共享 PostgreSQL 连接池、AsyncPostgresSaver 与 AsyncPostgresStore | 尚未由 Web 应用 lifespan 统一管理 |
| 评测 | BIRD EX 跑批、Schema Recall 脚本、G0–G3 配置 | 评测结果需结合配置、样本和运行方差解释 |
| Web API / 前端 | FastAPI 等依赖已声明 | FastAPI 应用、SSE 路由、审批 API、Next.js 前端均未实现 |

## 3. 当前代码架构

### 3.1 目录职责

~~~text
src/aegis_sql/
├── config.py                 # 统一运行配置
├── graph/
│   ├── builder.py             # build_graph()：唯一主图编译入口
│   ├── state.py               # AgentState / SchemaState / SQLCandidate
│   ├── edges.py                # Guard、HITL、执行结果的条件路由
│   ├── nodes/
│   │   ├── generators.py      # SQL Worker、Selector、候选预执行
│   │   ├── guard_exec.py      # Guard、只读执行、HITL、Fallback
│   │   ├── reflection.py      # 执行错误反馈与 SQL 重写
│   │   └── insight.py         # 文字摘要与 ECharts option
│   └── subgraphs/
│       └── schema_linking.py  # Schema / Value RAG 子图
├── guardrails/
│   └── ast_checker.py         # SQLGlot 静态校验
├── mcp_server/
│   └── sqlite_server.py       # FastMCP SQLite 工具与执行入口
├── rag/
│   ├── indexer.py             # BM25 语料与伴生 FTS5 索引
│   ├── retriever.py           # BM25 / Vector / RRF / 外键 / 值对齐
│   ├── vector.py              # pgvector 索引与向量查询
│   └── fusion.py              # RRF 排名融合
└── memory.py                  # PostgreSQL Checkpointer / Store
~~~

其他目录：

- tests/：单元测试与部分依赖真实数据/服务的测试。
- evals/：BIRD SQL 执行准确率与 Schema Recall 评测脚本。
- docker/pg-init/、docker-compose.yml：本地 PostgreSQL + pgvector 环境。
- docs/experiments/：实验结果摘要，不存放大型数据集或运行时缓存。

### 3.2 主图流程

~~~mermaid
flowchart TD
    Start["调用方提交 AgentState"] --> Init["init：规整问题"]
    Init --> Schema["schema_link：Schema / Value RAG 子图"]
    Schema --> Workers["Send：SQL Workers 并行生成"]
    Workers --> Selector["selector：SQL 静态过滤与候选选择"]
    Selector --> Guard["guard：SQLGlot 检查 / LIMIT"]
    Guard -->|通过| Execute["execute：SQLite 只读执行"]
    Guard -->|高危且非 eval_mode| HITL["hitl：LangGraph interrupt"]
    HITL -->|approved| Execute
    HITL -->|rejected| End["END"]
    Execute -->|执行成功（包括空结果）| Insight["insight：摘要 / 图表配置"]
    Execute -->|执行错误且可重试| Reflect["reflect：重写 SQL"]
    Reflect --> Guard
    Execute -->|重试耗尽| Fallback["fallback"]
    Insight --> End
    Fallback --> End
~~~

说明：

1. build_graph(checkpointer, store, llm=...) 编译主图；传入 llm 才启用 SQL 生成与执行链路。
2. eval_mode=True 会关闭 Guard 的 LIMIT 注入并放宽执行行数；但当前 Selector 自己仍使用默认 LIMIT，这是已知缺陷，见 TODO.md。
3. route_after_execute() 根据 exec_error / ok 判断执行是否成功；ok=True 的零行结果进入 Insight，不触发 Reflection。
4. Reflection 后固定回到 Guard，避免修正后的 SQL 绕过安全检查。

### 3.3 RAG 数据流

~~~mermaid
flowchart LR
    Q["自然语言问题"] --> BM25["BM25 表召回"]
    Q --> Vec["可选 pgvector 向量召回"]
    BM25 --> RRF["RRF 融合"]
    Vec --> RRF
    RRF --> FK["外键关联表扩展"]
    Q --> Terms["提取查询词"]
    Terms --> FTS["SQLite FTS5 值检索"]
    FK --> Schema["取回表结构并渲染"]
    FTS --> Schema
    Schema --> Prompt["召回表结构提供给 SQL Worker"]
    Schema --> Catalog["完整 Schema Catalog"]
    Catalog --> Selector["Selector / Guard 表列校验"]
~~~

- BM25 语料来自表名、列名和数据库列说明。
- 向量检索通过 AsyncPostgresStore 提供；Embedding 配置不完整时，Store 可退化为 KV，不应把占位嵌入结果解释成真实语义能力。
- FTS5 值检索用于把问题中的词与数据库实际存储值对齐。
- value_hints 按 table.column 聚合；例如 students.name 与 teachers.name 分开保存，避免同名列的真实值互相污染。

## 4. 安全边界与 HITL

### 4.1 SQL 执行安全

当前安全边界由多层组成：

1. **SQLGlot AST**：仅允许 SELECT / SetOperation 查询根节点，拦截多语句与写/管理语句；生产模式在没有 LIMIT 时注入上限，并拒绝负数或无效的 LIMIT 配置（LIMIT 0 合法）。Selector 与 Guard 均使用完整 Schema Catalog 校验物理表和列，SQLGlot Scope Resolver 负责解析 JOIN 别名、CTE、派生表及相关子查询；
2. **SQLite 只读连接**：使用 file:...?mode=ro 打开数据库。
3. **SQLite Authorizer**：在 execute_readonly_sql() 上只允许 SELECT、READ、FUNCTION、RECURSIVE 操作；默认拒绝其他动作，包括 DML、DDL、ATTACH、DETACH、PRAGMA，并显式拒绝 load_extension。
4. **执行资源控制**：Progress Handler 实现超时中断；查询结果行数限制为 1–10,000，采样值数量限制为 1–100。AST 注入上限允许 0（零行），拒绝负数。

**调用路径边界：**直接调用 FastMCP 的 execute_readonly_sql 工具不会经过 LangGraph AST Checker，因此不会自动获得 AST 白名单、Schema 预检或 LIMIT 注入；但仍会经过只读连接、SQLite Authorizer、超时和行数上限。若未来要求两种入口具有完全一致的 SQL 策略，应将共享的 SQL 预检下沉到执行入口，同时保留 eval_mode 的显式语义。

示例：SELECT COUNT(*) FROM schools 可以通过；DELETE FROM schools 即使绕过 AST 检查到达执行层，也会被 SQLite Authorizer 拒绝。

### 4.2 HITL 的真实范围

当前 guard_exec.py 已有 LangGraph interrupt() 节点，edges.py 根据批准状态决定继续还是结束。这是**图内暂停/恢复原语**，不是完整的用户审批产品：

- 没有 HTTP API 把中断事件交给浏览器。
- 没有审批查询与 resume 路由。
- 没有前端审批界面。
- SQLite Authorizer 的硬性拒绝不能被人工批准覆盖；写操作不应被设计成“批准后放行”。

未来若实现审批 API，审批对象必须绑定具体任务、数据库和 SQL，并且恢复后仍需经过 Guard 与 SQLite Authorizer。

## 5. 运行与依赖

| 技术 | 当前用途 |
|---|---|
| Python 3.12 / uv | 包管理、环境与锁文件 |
| LangGraph | Agent 状态图、并行 Worker、interrupt |
| SQLGlot | SQL AST 静态检查 |
| SQLite | BIRD 数据查询、FTS5 值索引 |
| FastMCP | 暴露 SQLite Schema / Value / Query 工具 |
| PostgreSQL + pgvector | Checkpoint、Store 与可选向量检索 |
| Pydantic Settings | .env / 环境变量配置 |
| FastAPI / Uvicorn / sse-starlette | 已声明依赖，当前没有应用入口或路由 |
| Langfuse | 已声明依赖，当前没有接入 Trace |

配置统一从 config.py::get_settings() 读取。Embedding Key 默认空字符串；配置不齐时不启用向量 Embedding。

当前仓库没有 FastAPI 启动入口。pyproject.toml 中的 aegis-sql console script 仍指向 __init__.py::main() 的占位实现，不应当作 Agent 服务启动命令。

## 6. 测试与评测

### 6.1 本地验证

~~~bash
uv sync --locked --group dev
uv run ruff check .
uv run pytest -q
~~~

GitHub Actions 对 Python 3.12 执行锁定依赖安装、Ruff 和 pytest。需要 BIRD 数据或 PostgreSQL 的测试在未准备相应资源时会跳过；轻量 CI 通过不等于所有集成场景均已覆盖。

### 6.2 评测入口

- evals/eval_runner.py：BIRD Mini-Dev SQL 执行结果对比，支持 G0–G3 消融配置、分层抽样和并发。
- evals/recall_eval.py：对 Gold SQL 引用表计算 BM25、向量、RRF 与外键扩展的 Recall。

历史实验摘要见：

- [Schema Retrieval Recall](experiments/retrieval-evaluation.md)
- [BIRD SQL Evaluation & Ablation](experiments/bird-evaluation-2026-12.md)

实验记录保留运行时配置和限制；由于原始报告目录 evals/reports/ 被 .gitignore 排除，归档中的数字是从历史开发记录整理的摘要。对外发布或比较算法前，应使用固定 commit、数据集版本和配置重新运行，并保存原始报告。

## 7. 目标架构（未实现）

后续可按优先级逐步增加：

1. **FastAPI 服务层**：应用 lifespan 统一管理 PostgreSQL Pool、Saver、Store 和 Graph；提供查询、任务状态、审批恢复接口。
2. **SSE**：向客户端推送节点状态、Token 与最终结果。
3. **可观测性**：将 LangGraph trace 接入 Langfuse。
4. **前端**：Next.js 展示会话、SQL、结果、图表和 HITL 交互。
5. **历史回溯**：在持久化 Checkpointer 已接入服务后，再设计安全的状态历史查询与分叉接口。

这些是 Roadmap，不代表当前仓库已有对应模块。任务优先级与已知缺陷统一维护在 TODO.md。
