# AegisSQL：系统设计与实现状态

> 最近核对：2026-12-14，基于当前仓库实现。本文区分**当前已实现**与**未来规划**；依赖已声明不代表功能已经接入。

## 1. 项目定位

AegisSQL 是一个以 BIRD Mini-Dev 为主要实验基准的 Text-to-SQL 研究原型。它将自然语言问题转换成 SQLite SQL，并通过 Schema 检索、SQL 生成、静态安全检查、只读查询或审批写入、自愈和结果摘要形成一条可测试的 Agent 流程。

当前重点是验证 Agent 与检索/执行算法，不是已经完成的企业级 Web 产品。FastAPI 应用入口、资源生命周期、健康检查、异步查询提交、Checkpointer 状态查询、HITL 审批恢复 API 和节点级 SSE 已实现；Next.js 工作台基础版已加入，且本地依赖、TypeScript 与 production build 已验证。Langfuse Trace 与身份认证仍未实现。

## 2. 当前实现状态

| 模块 | 当前实现 | 边界 / 未完成项 |
|---|---|---|
| 配置 | config.py 使用 Pydantic Settings 读取 .env 和环境变量 | get_settings() 有进程内缓存；改环境变量后需重启进程或清缓存 |
| Schema RAG | BM25、可选向量召回、RRF、外键扩展；主图同时保留完整表列 Catalog | 向量检索需要配置 Embedding 并构建索引 |
| Value RAG | SQLite FTS5 值索引与查询词匹配 | 提示按 table.column 聚合，避免跨表同名列混淆 |
| SQL 生成 | LangGraph Send 派生 decompose 与 execution_plan 两个 Worker | 只有完整预览的列结构、行数、数据和排序语义均一致时才跳过 Judge；其他情况交给 LLM Judge |
| SQL Guard | SELECT 直接通过；DML 与 CREATE / DROP / ALTER TABLE 需要审批；ATTACH / DETACH / PRAGMA 等硬拒绝 | Selector 与 Guard 均使用完整 Schema Catalog；查询及写入目标表/列均在执行前校验 |
| SQLite 执行 | SELECT 使用 mode=ro；审批写入使用 mode=rw、事务、超时 Progress Handler 与 SQLite Authorizer | 写入仅对 SQL_WRITE_ENABLED_DB_IDS 中的非 BIRD 数据库开放；MCP 仍只暴露只读执行工具 |
| 自愈 | 执行失败后 Reflection，随后固定回到 Guard | 执行成功但返回零行时作为合法结果进入 Insight |
| HITL | 图内 interrupt()；审批 ID 绑定 thread_id / SQL / db_id；HTTP approve / reject 通过 Command(resume=...) 恢复，批准后回 Guard 复核 | 已有本地工作台审批 UI，但无身份认证；BIRD 与危险操作始终拒绝 |
| Insight | LLM 生成文字摘要；按结果形状生成简单 ECharts 柱状图配置 | 工作台展示摘要和图表配置 JSON；尚未接入 ECharts 渲染 |
| 持久化 | open_memory() 封装共享 PostgreSQL 连接池、AsyncPostgresSaver 与 AsyncPostgresStore | 已由 FastAPI lifespan 在进程级统一管理 |
| Web 服务入口 | FastAPI create_app()、lifespan、共享 LLM / Graph 初始化、查询 / 状态 / SSE / 审批 API | 启动要求 LLM_API_KEY 与 PostgreSQL 可用；没有身份认证，不应暴露到不可信网络 |
| 前端 | Next.js App Router + TypeScript 单页工作台；数据库发现、查询提交、SSE 进度、SQL / 结果展示、HITL 决策与 Thread 恢复 | 无登录和图表渲染 |
| 评测 | BIRD EX 跑批、Schema Recall 脚本、G0–G3 配置 | 评测结果需结合配置、样本和运行方差解释 |

## 3. 当前代码架构

### 3.1 目录职责

~~~text
src/aegis_sql/
├── api/
│   └── app.py                # FastAPI app factory、lifespan、查询与状态路由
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
    Guard -->|SELECT 通过| Execute["execute：SELECT mode=ro / 审批写入 mode=rw"]
    Guard -->|授权库中的写操作| HITL["hitl：LangGraph interrupt"]
    HITL -->|approved| Guard
    HITL -->|rejected| End["END"]
    Guard -->|审批对象复核通过| Execute
    Guard -->|未授权 / 危险 SQL| End
    Execute -->|执行成功（包括空结果）| Insight["insight：摘要 / 图表配置"]
    Execute -->|执行错误且可重试| Reflect["reflect：重写 SQL"]
    Reflect --> Guard
    Execute -->|重试耗尽| Fallback["fallback"]
    Insight --> End
    Fallback --> End
~~~

说明：

1. build_graph(checkpointer, store, llm=...) 编译主图；传入 llm 才启用 SQL 生成与执行链路。
2. eval_mode=True 会同时关闭 Selector 与 Guard 的 LIMIT 注入，并放宽执行行数；显式 limit=0 仍表示返回零行。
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

1. **SQLGlot AST**：SELECT / SetOperation 直接通过；INSERT / UPDATE / DELETE 与 CREATE / DROP / ALTER TABLE 只有显式启用写操作时才标记为需审批。多语句、ATTACH、DETACH、PRAGMA、临时表和未支持的 DDL 始终拒绝。SELECT 在生产模式下按需注入 LIMIT；写操作不注入 LIMIT。
2. **只读执行通道**：execute_readonly_sql() 使用 file:...?mode=ro，只允许 SELECT、READ、FUNCTION、RECURSIVE；即使有人绕过图内审批，直接调用 MCP 工具也不能写库。
3. **审批写入通道**：execute_approved_sql() 不注册为 MCP 工具。只有图内收到明确批准、恢复请求回传与 SQL + db_id 绑定的 approval_id、审批记录仍与当前 SQL / db_id 一致，且 db_id 在 SQL_WRITE_ENABLED_DB_IDS 白名单中时才会执行。BIRD dev_tables.json 中的数据库始终只读，不能通过配置覆盖。
4. **SQLite Authorizer**：写入通道只允许 main 数据库中的 INSERT / UPDATE / DELETE 与普通表 CREATE / DROP / ALTER；ATTACH、DETACH、PRAGMA、load_extension、临时表、虚拟表和其他 DDL 仍然拒绝。
5. **事务与资源控制**：写操作使用 BEGIN IMMEDIATE；成功提交，SQL 执行失败时回滚。Progress Handler 实现超时中断；返回行数限制为 1–10,000。SELECT 的 AST 注入上限允许 0（零行），拒绝负数。

写权限配置示例：

~~~dotenv
SQL_WRITE_ENABLED_DB_IDS=customer_db,inventory_db
~~~

自定义数据库文件放在 AEGIS_DATA_DIR/minidev/MINIDEV/dev_databases/<db_id>/<db_id>.sqlite，并且不能出现在官方 dev_tables.json 的 BIRD 数据库清单中。配置为空时所有数据库均只读。

**调用路径边界：**直接调用 FastMCP 的 execute_readonly_sql 工具不会经过 LangGraph AST Checker，因此不会自动获得 AST 白名单、Schema 预检或 LIMIT 注入；但仍会经过只读连接、SQLite Authorizer、超时和行数上限。若未来要求两种入口具有完全一致的 SQL 策略，应将共享的 SQL 预检下沉到执行入口，同时保留 eval_mode 的显式语义。

示例：SELECT COUNT(*) FROM schools 通过只读通道执行；DELETE FROM schools 直接调用 MCP 的 execute_readonly_sql() 会被 Authorizer 拒绝，而在白名单自定义库中通过 HITL 审批的 DELETE 才能进入受限写入通道。

### 4.2 HITL 的真实范围

当前 guard_exec.py 使用 LangGraph interrupt() 暂停写操作；FastAPI 将中断暴露为待审批状态，并通过 `POST /api/v1/query/{thread_id}/approval` 接收 approve / reject 决策：

- SELECT 不需要审批，Guard 通过后直接走只读执行通道。
- 白名单中的非 BIRD 数据库可对 INSERT / UPDATE / DELETE 与普通表 CREATE / DROP / ALTER 发起审批；拒绝后图直接结束，不执行 SQL。
- 审批 ID 由 thread_id、db_id 和待审 SQL 共同计算；中断 payload 同时包含这些字段及操作类型。HTTP 恢复前必须确认当前 Checkpointer 中只有一个待处理的 approve_sql interrupt，且 thread_id、approval_id、db_id、selected_sql、pending_approval_sql 和 sql_operation 全部一致。
- API 只接受 `decision: "approve" | "reject"` 与 approval_id，不接受客户端提交 SQL 或任意 AgentState。批准后通过 `Command(resume=...)` 恢复图，并重新经过 Guard；拒绝后路由到 END。
- BIRD 数据库始终只读；ATTACH / DETACH / PRAGMA / load_extension 等操作不能通过审批放行。
- 已有本地 Next.js 审批界面，但目前没有身份认证；FastAPI 默认只监听 `127.0.0.1`，不得直接暴露到不可信网络。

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
| FastAPI / Uvicorn | 应用工厂、lifespan、进程级 Graph / Memory 初始化、GET /health 已实现 |
| sse-starlette | FastAPI 查询进度 SSE：节点生命周期、审批等待/决定、终态事件与断线重放 |
| Next.js / React / TypeScript | 独立 frontend/ App Router 工作台；通过同源 Rewrite 代理 FastAPI 与 SSE |
| Node.js / npm | 前端开发、单元测试、类型检查与生产构建 |
| Langfuse | 已声明依赖，当前没有接入 Trace |

配置统一从 config.py::get_settings() 读取。Embedding Key 默认空字符串；配置不齐时不启用向量 Embedding。

`uv run aegis-sql` 通过 `__init__.py::main()` 启动 Uvicorn，并使用工厂模式加载 `aegis_sql.api.app:create_app`。默认监听 `127.0.0.1:8000`；服务启动前要求配置 `LLM_API_KEY` 并成功打开 PostgreSQL 连接池。当前提供异步 `POST /api/v1/query`、持久化状态查询 `GET /api/v1/query/{thread_id}`、SSE 事件流 `GET /api/v1/query/{thread_id}/events` 和审批恢复 `POST /api/v1/query/{thread_id}/approval`。查询与审批恢复都在当前进程的后台任务中调用 LangGraph 的 `astream_events(version="v2")`；状态读取通过 Checkpointer 的 `aget_state()` 完成。待审批状态可在服务重启后通过持久化 checkpoint 恢复；普通运行中任务不会自动恢复。SSE 事件历史仅在当前进程内保留，服务重启或游标过期时以 checkpoint 当前状态发送 resync 快照，不承诺跨重启重放完整事件历史。服务默认监听回环地址且没有身份认证，不应直接暴露到不可信网络。

### 5.1 HTTP API

| Method | Path | 行为 |
|---|---|---|
| POST | `/api/v1/query` | 校验 db_id 与数据库文件，创建独立 thread_id，启动后台 `graph.astream_events(version="v2")`，立即返回 202、thread_id 和状态地址 |
| GET | `/api/v1/databases` | 扫描配置的数据集目录，返回具有匹配 SQLite 文件的数据库 ID 列表 |
| GET | `/api/v1/query/{thread_id}` | 通过 Checkpointer 读取状态；执行中返回 `running`，图内审批中断返回 `awaiting_approval`，拒绝后返回 `rejected` |
| GET | `/api/v1/query/{thread_id}/events` | SSE 实时推送查询、Graph 节点、审批和终态事件；支持 `Last-Event-ID` 重放及 checkpoint 快照 resync |
| POST | `/api/v1/query/{thread_id}/approval` | 校验当前中断 payload 的 thread_id / approval_id / SQL / db_id，接受 approve / reject 并通过 `Command(resume=...)` 恢复图；返回 202 |

请求字段为 `db_id`、`question` 和可选 `evidence`。请求模型拒绝额外字段，调用方不能传入或伪造 AgentState / HITL 审批状态。未知数据库返回 404，非法输入返回 422。

POST 查询接口创建当前服务进程内的 asyncio 后台任务并立即返回 202；GET 状态接口读取 Checkpointer 快照，首次 checkpoint 写入前从进程内任务登记表返回 running。Graph 通过 `astream_events(version="v2")` 驱动后台任务，API 只转发白名单节点名与筛选后的公开字段，不暴露完整 AgentState、Schema Catalog 或内部 Prompt。SSE 事件包含 `query.started`、`graph.node.started`、`graph.node.completed`、`approval.required`、`approval.decision_submitted` 以及 `query.completed / query.rejected / query.failed`。审批等待不是终态：事件流保持打开，审批恢复后继续推送；批准后 Graph 仍按原有路径回 Guard 复核。

每个 thread 的事件 ID 从 1 递增，进程内保留最近 256 条事件；`Last-Event-ID` 用于重放尚在缓冲区内的后续事件。游标超出保留范围或服务重启导致事件历史丢失时，发送 `query.resync` 和当前 Checkpointer 快照，再继续接收新事件。事件历史不写入 PostgreSQL，因此不承诺跨重启重放完整节点历史；持久化 checkpoint 仍是查询状态的权威来源。当前提供节点级进度，不提供 LLM Token 级流式输出，因为现有节点的模型调用仍使用一次性 `ainvoke()`。SSE 使用 `sse-starlette`，无需额外数据库表或任务队列。

审批 POST 只接受当前 thread 的待审批 ID 和 approve / reject 决策，并创建后台 Graph resume 任务；重复审批、错误 ID、非待审批状态或跨 thread 请求返回 409（不存在的 thread 返回 404）。服务关闭时会取消仍在运行的任务；已持久化的审批中断可在重启后恢复，普通运行中任务不会自动恢复。服务默认只监听 `127.0.0.1`，没有身份认证，不应直接暴露到不可信网络。

### 5.2 Next.js 工作台

前端独立放在仓库根目录的 `frontend/`，不改变 Python 的 `src/aegis_sql/` 包布局：

- `src/app/`：App Router 页面、根布局与全局样式。
- `src/components/workbench.tsx`：查询输入、会话列表、Thread 恢复和 SSE 生命周期。
- `src/components/approval-panel.tsx`：显示后端提供的待审批 SQL，并只提交 approval_id 与 approve / reject 决策。
- `src/components/progress-panel.tsx`：展示 Graph 节点级事件。
- `src/components/result-panel.tsx`：展示 SQL 结果表格、摘要、ECharts 图表和可选图表配置 JSON。
- `src/components/chart-view.tsx`：按需加载 ECharts，渲染后端图表配置并管理图表实例生命周期。
- `src/lib/api.ts`：封装查询提交、状态读取和审批 API；`workbench-utils.mjs` 提供事件展示逻辑与 Node 内置测试。

浏览器只访问 Next.js 同源的 `/api/*`。`next.config.ts` 使用 Rewrite 将请求（包括 SSE）转发到 `AEGIS_API_BASE_URL`，默认是 `http://127.0.0.1:8000`，因此开发环境不需要额外开放 FastAPI CORS。工作台通过 `GET /api/v1/databases` 获取数据库 ID；后端扫描 `AEGIS_DATA_DIR/minidev/MINIDEV/dev_databases/` 下符合命名规则且存在同名 `.sqlite` 文件的目录，包含 BIRD 与自定义 SQLite 数据库。目录不存在时返回空列表，不会打开或修改数据库内容；前端用下拉框选择数据库，加载失败时提供错误提示和重试。

新查询先调用 `POST /api/v1/query` 获取服务端生成的 thread_id，再连接 `GET /api/v1/query/{thread_id}/events`。浏览器 EventSource 自动携带 `Last-Event-ID`；界面处理 `query.snapshot` / `query.resync`，并在 `query.completed`、`query.rejected`、`query.failed` 或 `query.interrupted` 后关闭连接。待审批状态不是终态，用户决定后复用同一事件流接收恢复执行结果。

最近查询列表只在浏览器 localStorage 保存 thread_id、db_id、问题和状态摘要；查询状态与结果仍以服务端 PostgreSQL Checkpointer 为准。前端不连接 SQLite、不提交 SQL、不自行判断 SQL 是否安全。身份认证未实现，因此前后端都只适合本地可信开发环境。

运行要求 Node.js 20.9+；首次配置前端时，在 `frontend/` 执行 `cp .env.example .env.local` 和 `npm ci`，再执行 `npm run dev`。`frontend/package-lock.json` 已纳入版本控制，新环境使用 `npm ci` 按锁文件安装依赖。前端依赖、TypeScript 检查与 production build 已在本地验证；可从仓库根目录执行 `python3 scripts/dev.py` 同时启动 API 与 Web。脚本先启动 API 并轮询 `http://127.0.0.1:8000/health`，仅在 FastAPI lifespan 完成（包括 PostgreSQL 连接池成功打开）后启动 Web；默认等待 30 秒，API 提前退出或超时会停止启动并提示检查 PostgreSQL / `PG_DSN`、`LLM_API_KEY` 与 API 日志。Ctrl+C 或任一服务退出时会清理两个进程组及其子进程；脚本不会运行 `npm install` / `npm ci`，Python 环境仍由 `uv run` 按项目配置管理。

## 6. 测试与评测

### 6.1 本地验证

~~~bash
uv sync --locked --group dev
uv run ruff check .
uv run pytest -q -m "not integration"
~~~

pytest 使用以下标记区分外部资源：`integration`（所有外部资源测试）、`bird`（本地 BIRD Mini-Dev 数据）、`postgres`（PostgreSQL 服务）和 `pgvector`（BIRD + PostgreSQL / pgvector 联合测试）。纯单元测试不得因缺少这些资源而跳过；保留的 `skipif` 只保护确实访问外部资源的测试。

GitHub Actions 对 Python 3.12 执行锁定依赖安装与 Ruff；Quality Job 只运行 `not integration` 的纯单元测试，并收集集成测试清单。独立 PostgreSQL Job 使用 pgvector 镜像运行不依赖 BIRD 的 PostgreSQL 往返测试。BIRD 数据不随仓库分发，因此 BIRD 与 pgvector 联合测试需在准备好数据集的环境中运行：

~~~bash
uv run pytest -q -m "bird and not pgvector"
uv run pytest -q -m "postgres and not bird"
uv run pytest -q -m pgvector
uv run pytest -q  # 所有测试；缺少资源时按测试级 skipif 跳过
~~~

`tests/test_api_hitl_e2e.py` 使用真实编译的 LangGraph 主图、Mock LLM、MemorySaver 和临时 SQLite 数据库，贯通 FastAPI 查询提交、SQL 生成、Guard、interrupt、HTTP approve / reject、Command resume 与真实 SQLite 写入。批准用例验证恢复后重新经过 Guard 并提交 DELETE；拒绝用例验证图结束且数据库内容不变。该测试不依赖真实 LLM API、PostgreSQL 或 BIRD 数据。

`tests/test_graph_selfheal_e2e.py` 使用真实编译的 LangGraph 主图、脚本化 Mock LLM 和临时 SQLite 数据库，验证 SQL 通过 Guard 后发生真实 SQLite 运行时错误、Reflection 收到错误并修正 SQL、修正 SQL 再次经过 Guard 后成功执行。另以 `max_retry=1` 验证最多执行一次重试，耗尽后进入 fallback。该测试不依赖真实 LLM API、PostgreSQL 或 BIRD 数据。

### 6.2 评测入口

- evals/eval_runner.py：BIRD Mini-Dev SQL 执行结果对比，支持 G0–G3 消融配置、分层抽样和并发。
- evals/recall_eval.py：对 Gold SQL 引用表计算 BM25、向量、RRF 与外键扩展的 Recall。

历史实验摘要见：

- [Schema Retrieval Recall](experiments/retrieval-evaluation.md)
- [BIRD SQL Evaluation & Ablation](experiments/bird-evaluation-2026-12.md)

实验记录保留运行时配置和限制；由于原始报告目录 evals/reports/ 被 .gitignore 排除，归档中的数字是从历史开发记录整理的摘要。对外发布或比较算法前，应使用固定 commit、数据集版本和配置重新运行，并保存原始报告。

## 7. 后续路线图

后续可按优先级逐步增加：

1. **FastAPI API**：应用入口、lifespan、查询提交、Checkpointer 状态查询、HITL 审批恢复和节点级 SSE 事件流已实现。
2. **可观测性**：将 LangGraph trace 接入 Langfuse；如确有前端实时打字需求，再评估 LLM Token 级流式输出。
3. **前端**：Next.js 展示会话、SQL、结果、图表、节点进度和 HITL 交互。
4. **历史回溯**：在持久化 Checkpointer 已接入服务后，再设计安全的状态历史查询与分叉接口。

这些是 Roadmap，不代表当前仓库已有对应模块。任务优先级与已知缺陷统一维护在 TODO.md。
