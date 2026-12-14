# AegisSQL

AegisSQL 是一个基于 LangGraph 的 Text-to-SQL 研究原型：将自然语言问题转换为 SQLite SQL，并通过 Schema 检索、SQL 安全检查、只读查询或审批写入和错误自愈生成结果摘要。当前主要以 BIRD Mini-Dev 作为开发与评测数据集，BIRD 数据库始终只读。

> **项目状态：研究原型，尚不是可直接部署的 Web 产品。** 当前有 LangGraph Agent、RAG、SQLite MCP 工具、PostgreSQL 记忆封装和评测脚本；FastAPI 应用入口、资源生命周期管理、异步查询、Checkpointer 状态查询、HITL 审批/恢复 API 与节点级 SSE 已实现；Next.js 工作台基础版已加入，已完成本地依赖安装、TypeScript 检查和 production build 验证。身份认证尚未实现，不应直接暴露到不可信网络。

## 已实现能力

- **Schema / Value Retrieval**：BM25、可选 pgvector 向量召回、RRF 融合、外键扩展和 SQLite FTS5 值检索。
- **SQL Generation**：LangGraph Send 并行生成候选 SQL，并由 Selector 选择候选。
- **SQL Guardrails**：SELECT 直接执行；DML 与普通表 DDL 需要 HITL 审批；ATTACH / DETACH / PRAGMA 等危险操作始终拒绝。
- **Execution & Self-healing**：SELECT 走只读连接；审批写入只对显式授权的非 BIRD 数据库开放，并在事务中执行；超时中断、结果截断标记和执行错误自愈均保留。
- **Graph-level HITL**：通过 `POST /api/v1/query/{thread_id}/approval` 提交明确的 approve / reject 决策，服务端校验 checkpoint 中的 thread_id、approval_id、SQL 与 db_id 后使用 `Command(resume=...)` 恢复图；Next.js 工作台提供待审批 SQL 的确认界面。
- **Evaluation**：BIRD Mini-Dev EX 跑批和 Schema Recall 评测脚本。
- **Persistence**：open_memory() 封装 PostgreSQL Checkpointer 与 Store；是否启用向量索引取决于 Embedding 配置。
- **Service Bootstrap**：FastAPI lifespan 在进程启动时创建共享 LLM、PostgreSQL Checkpointer / Store 和 LangGraph，退出时关闭连接池；提供健康检查、查询、状态、SSE 和审批恢复 API。
- **Next.js Workbench**：提供单页查询工作台，连接现有查询 API / SSE，展示 SQL、执行进度、结果表格，并通过后端审批 API 提交明确的 approve / reject 决策。

## 当前架构

~~~mermaid
flowchart TD
    Caller["Python 调用方 / BIRD 评测脚本"] --> Graph["build_graph()"]
    Graph --> Schema["Schema Linking 子图"]
    Schema --> Retrieval["BM25 + 可选 Vector + RRF + FK + FTS5"]
    Retrieval --> Workers["Send 并行 SQL Workers"]
    Workers --> Selector["Selector"]
    Selector --> Guard["SQLGlot AST Guard"]
    Guard -->|SELECT 通过| Execute["SELECT mode=ro / 审批写入 mode=rw"]
    Guard -->|授权库写操作| HITL["LangGraph interrupt"]
    HITL -->|批准| Guard
    HITL -->|拒绝| End["结束"]
    Guard -->|审批绑定复核通过| Execute
    Guard -->|危险 / 未授权| End
    Execute -->|执行错误| Reflect["Reflection"]
    Reflect --> Guard
    Execute -->|成功（包括空结果）| Insight["Insight + 可选 ECharts 配置"]
    Insight --> End
~~~

当前图由 src/aegis_sql/graph/builder.py 中的 build_graph() 编译。未传入 LLM 时，图只执行初始化和 Schema Linking；传入 LLM 后才启用 SQL Worker、Selector、Guard、执行、自愈和 Insight 节点。

## 目录结构

~~~text
aegis-sql/
├── .github/workflows/ci.yml
├── docker/
│   └── pg-init/                  # PostgreSQL 初始化 SQL
├── docs/
│   ├── DESIGN.md                 # 当前架构、边界与状态
│   ├── TODO.md                   # 活跃任务与优先级
│   └── experiments/              # 已有实验结果的摘要归档
├── evals/
│   ├── eval_runner.py            # BIRD Mini-Dev SQL 执行准确率评测
│   └── recall_eval.py            # Schema Recall 评测
├── frontend/
│   ├── src/app/                  # Next.js App Router 页面与样式
│   ├── src/components/           # 工作台、审批、进度和结果组件
│   └── package.json
├── scripts/
│   └── dev.py                   # 一键启动 FastAPI 与 Next.js
├── src/aegis_sql/
│   ├── api/
│   │   └── app.py                # FastAPI app factory、lifespan、查询、状态与审批路由
│   ├── config.py                 # Pydantic Settings 配置入口
│   ├── graph/                    # LangGraph 状态、节点、路由与子图
│   ├── guardrails/               # SQLGlot AST 检查
│   ├── mcp_server/               # SQLite FastMCP 工具服务
│   ├── rag/                      # BM25、FTS5、向量检索与融合
│   └── memory.py                 # PostgreSQL Checkpointer / Store 生命周期封装
├── tests/
├── .env.example
├── docker-compose.yml
├── pyproject.toml
└── uv.lock
~~~

BIRD 数据集、SQLite 数据库、索引缓存和评测原始输出属于本地数据，不提交到 Git；对应路径已由 .gitignore 排除。

## 环境准备

要求 Python 3.12、uv，以及运行 PostgreSQL/pgvector 的 Docker 环境。

~~~bash
uv sync --locked --group dev
cp .env.example .env
~~~

编辑 .env：

- 设置 POSTGRES_PASSWORD。
- 将 PG_DSN 中的 __PASSWORD__ 替换为同一个数据库密码。
- 设置 LLM_API_KEY 和所需的 LLM_BASE_URL / LLM_MODEL。
- EMBEDDING_API_KEY 与 EMBEDDING_BASE_URL 可选；未配置时向量索引不启用，Store 仍可作为 KV Store 使用。

启动 PostgreSQL：

~~~bash
docker compose up -d
~~~

BIRD Mini-Dev 数据不随仓库分发。评测前需准备以下文件：

- 题目文件：data/bird_mini_dev/mini_dev_sqlite_2026.jsonl
- 数据库与 Schema：data/bird_mini_dev/minidev/MINIDEV/，其中包含 dev_tables.json 和 dev_databases/。

目前仓库没有自动下载 BIRD 数据的脚本；请按数据集发布方的许可与说明自行准备数据。

## 常用命令

一键启动 API 与 Web 工作台（macOS / Linux；要求 uv、Node.js 20.9+，并已在 `frontend/` 安装 npm 依赖）：

~~~bash
python3 scripts/dev.py
~~~

脚本先从仓库根目录启动 `uv run aegis-sql`，并轮询 `http://127.0.0.1:8000/health`；只有 FastAPI 完成启动（包括 PostgreSQL 连接池成功打开）后，才从 `frontend/` 启动 `npm run dev`。默认最多等待 30 秒；API 提前退出或等待超时会停止启动，并提示检查 PostgreSQL / `PG_DSN`、`LLM_API_KEY` 和 API 日志。两边日志分别标记为 `[API]` 和 `[WEB]`。按 Ctrl+C 会同时停止两个服务及其子进程；任一服务退出或启动失败时，另一个也会被停止。脚本不会运行 `npm install` / `npm ci`；Python 环境仍由 `uv run` 按项目配置管理。

启动 API 服务（需要可用的 PostgreSQL，以及已配置的 `LLM_API_KEY`）：

~~~bash
uv run aegis-sql
~~~

服务默认监听 `127.0.0.1:8000`，健康检查：

~~~bash
curl http://127.0.0.1:8000/health
~~~

启动 Next.js 工作台（另开一个终端；要求 Node.js 20.9 或更新版本）：

~~~bash
cd frontend
cp .env.example .env.local
npm ci
npm run dev
~~~

打开 `http://127.0.0.1:3000`。默认通过 Next.js Rewrite 将 `/api/*` 与 `/health` 代理到 `http://127.0.0.1:8000`；如 API 地址不同，在 `frontend/.env.local` 中设置 `AEGIS_API_BASE_URL`。`frontend/package-lock.json` 已纳入版本控制；新环境使用 `npm ci` 按锁文件安装依赖。工作台会调用 `GET /api/v1/databases` 自动发现可用 SQLite 数据库，并在数据库下拉框中供选择。

查看可用数据库：
~~~bash
curl http://127.0.0.1:8000/api/v1/databases
~~~

接口返回按数据库 ID 排序的列表，例如 `{"databases":["california_schools"]}`。扫描只检查数据库目录及对应的 `.sqlite` 文件是否存在，不会打开或修改数据库内容。

提交一次自然语言查询（`db_id` 必须是 `AEGIS_DATA_DIR/minidev/MINIDEV/dev_databases/` 下已存在的数据库）：

~~~bash
curl -X POST http://127.0.0.1:8000/api/v1/query \
  -H "Content-Type: application/json" \
  -d '{"db_id":"california_schools","question":"How many schools are there?"}'
~~~

`POST` 立即返回 HTTP 202、`status: "running"` 和服务端生成的 `thread_id`（同时在 `Location` 响应头提供状态地址）。随后轮询该 ID 获取 SQL、执行结果、摘要和最新状态：

~~~bash
curl http://127.0.0.1:8000/api/v1/query/<thread_id>
~~~

也可以通过 SSE 实时接收 Graph 进度与结果（`curl -N` 禁止客户端缓冲）：

~~~bash
curl -N http://127.0.0.1:8000/api/v1/query/<thread_id>/events
~~~

浏览器的 `EventSource` 会自动携带 `Last-Event-ID` 重连；其他客户端可在重连时显式传入：

~~~bash
curl -N -H "Last-Event-ID: 7" \
  http://127.0.0.1:8000/api/v1/query/<thread_id>/events
~~~

SSE 使用逐查询递增的整数事件 ID。主要事件包括：

- `query.started`：查询已接收。
- `graph.node.started` / `graph.node.completed`：LangGraph 节点开始 / 完成；Selector、Guard、Execute、Reflection 等节点会附带经过筛选的公开字段。
- `approval.required`：图暂停并等待人工审批；事件流保持打开，批准或拒绝后继续接收后续事件。
- `approval.decision_submitted`：审批决定已提交。
- `query.completed` / `query.rejected` / `query.failed`：终态结果。

事件历史在当前服务进程内按查询保留最近 256 条；客户端携带有效游标重连时会重放后续事件。若游标已过期或服务重启导致历史丢失，服务会发送 `query.resync`，其中包含 Checkpointer 当前快照，然后继续推送新事件。客户端收到 `query.completed`、`query.rejected`、`query.failed` 或 `query.interrupted` 后应关闭 EventSource，避免浏览器对已结束的流自动重连。当前是节点级进度流，不包含 LLM Token 级流式输出。

如果状态为 `awaiting_approval`，先从状态响应的 `approval.approval_id` 读取审批 ID，再明确批准或拒绝。服务端不会接受客户端提交 SQL：

~~~bash
curl -X POST http://127.0.0.1:8000/api/v1/query/<thread_id>/approval \
  -H "Content-Type: application/json" \
  -d '{"approval_id":"<approval_id>","decision":"approve"}'
~~~

将 `decision` 改为 `reject` 可拒绝该操作。审批请求返回 HTTP 202，之后继续轮询同一个 thread_id；拒绝完成后状态为 `rejected`。

运行静态检查和纯单元测试（不需要 BIRD 或 PostgreSQL）：

~~~bash
uv run ruff check .
uv run pytest -q -m "not integration"
~~~

测试按资源依赖分类，仍保留单个测试的资源检查，缺少数据或服务时会安全跳过：

~~~bash
# 全部当前可运行的测试（缺少外部资源的测试自动跳过）
uv run pytest -q

# BIRD 数据集测试（不包含 pgvector 联合测试）
uv run pytest -q -m "bird and not pgvector"

# PostgreSQL 服务测试（不需要 BIRD 数据）
uv run pytest -q -m "postgres and not bird"

# BIRD + PostgreSQL + pgvector 联合测试
uv run pytest -q -m pgvector
~~~

pytest 标记说明：`integration` 表示依赖外部资源；`bird` 表示依赖本地 BIRD Mini-Dev 数据；`postgres` 表示依赖 PostgreSQL；`pgvector` 表示同时依赖 BIRD 数据和启用 pgvector 的 PostgreSQL。

GitHub Actions 将纯单元测试与 PostgreSQL 集成测试分开运行，并收集集成测试清单。BIRD 数据不随仓库分发，因此 BIRD 与 pgvector 联合测试需在准备好数据集的环境中运行。

HITL 端到端测试位于 `tests/test_api_hitl_e2e.py`：使用真实编译的 LangGraph、Mock LLM、MemorySaver 和临时 SQLite 数据库，不需要真实 LLM API、PostgreSQL 或 BIRD 数据。可单独运行：

~~~bash
uv run pytest -q tests/test_api_hitl_e2e.py
~~~

该测试通过 HTTP 提交 DELETE，分别验证批准后 SQLite 行被真实删除、拒绝后数据保持不变，并检查批准恢复会重新经过 Guard。

Reflection 自愈端到端测试位于 `tests/test_graph_selfheal_e2e.py`：使用真实 LangGraph 主图、脚本化 Mock LLM 和临时 SQLite 数据库，不需要真实 LLM API、PostgreSQL 或 BIRD 数据。可单独运行：

~~~bash
uv run pytest -q tests/test_graph_selfheal_e2e.py
~~~

该测试用 SQLite 运行时整数溢出触发真实执行错误，验证 Reflection 根据错误修正 SQL、修正结果重新经过 Guard 后成功执行；另验证达到 `max_retry` 后进入 fallback，不会无限重试。

运行一轮 BIRD 评测（需要数据集、PostgreSQL 和 LLM 配置）：

~~~bash
uv run python evals/eval_runner.py --config G3 --sample strat --limit 50 --concurrency 3
~~~

查看评测参数：

~~~bash
uv run python evals/eval_runner.py --help
uv run python evals/recall_eval.py --help
~~~

MCP Server 使用 stdio 传输，可由兼容的 MCP Host 启动：

~~~bash
uv run python -m aegis_sql.mcp_server.sqlite_server
~~~

`uv run aegis-sql` 会启动 FastAPI 服务。除 `GET /health` 外，当前提供异步查询提交 `POST /api/v1/query`、Checkpointer 状态查询 `GET /api/v1/query/{thread_id}`，以及审批恢复 `POST /api/v1/query/{thread_id}/approval`。查询任务在当前服务进程的后台运行，图状态由 PostgreSQL Checkpointer 持久化；服务重启不会自动恢复尚未完成的后台任务，但已持久化的待审批中断可以在服务重启后由审批接口恢复。服务启动时要求配置 `LLM_API_KEY` 并能够连接 PostgreSQL；服务默认只监听本机回环地址，尚未提供身份认证，不应暴露到不可信网络。

## 安全边界

- SQL AST 层允许 SELECT 自动执行；INSERT / UPDATE / DELETE 与普通表 CREATE / DROP / ALTER TABLE 需要审批。
- SELECT 始终使用 mode=ro；审批写入使用独立 mode=rw 事务通道，只允许 SQL_WRITE_ENABLED_DB_IDS 白名单中的非 BIRD 数据库。
- BIRD 数据库始终只读。ATTACH / DETACH / PRAGMA / load_extension、临时表和未支持 DDL 始终拒绝。
- 审批 ID 绑定 thread_id、SQL 与 db_id；审批 API 只接受当前 Checkpointer 中待处理的 approval_id 和 approve / reject 决策，不接受客户端提交 SQL。批准后重新经过 Guard；审批写入执行器不作为 MCP 工具暴露。Next.js 工作台提供审批界面，但当前没有身份认证，服务仅适合本机回环访问。

配置示例：

~~~dotenv
SQL_WRITE_ENABLED_DB_IDS=customer_db,inventory_db
~~~

自定义数据库文件放在 `AEGIS_DATA_DIR/minidev/MINIDEV/dev_databases/<db_id>/<db_id>.sqlite`，且不能出现在官方 `dev_tables.json` 中。配置为空时所有数据库均只读。

## 文档

- [系统设计与实现状态](docs/DESIGN.md)
- [当前任务清单](docs/TODO.md)
- [实验结果归档](docs/experiments/)

实验结果是历史运行记录，不等同于 CI 保证；正式对外引用前应使用当前代码、固定配置和可追溯的原始报告重新运行。
