# AegisSQL

AegisSQL 是一个基于 LangGraph 的 Text-to-SQL 研究原型：将自然语言问题转换为 SQLite 查询，并通过 Schema 检索、SQL 安全检查、只读执行和错误自愈生成结果摘要。当前主要以 BIRD Mini-Dev 作为开发与评测数据集。

> **项目状态：研究原型，尚不是可直接部署的 Web 产品。** 当前有 LangGraph Agent、RAG、SQLite MCP 工具、PostgreSQL 记忆封装和评测脚本；FastAPI HTTP API、SSE 服务、审批 API 和前端尚未实现。

## 已实现能力

- **Schema / Value Retrieval**：BM25、可选 pgvector 向量召回、RRF 融合、外键扩展和 SQLite FTS5 值检索。
- **SQL Generation**：LangGraph Send 并行生成候选 SQL，并由 Selector 选择候选。
- **SQL Guardrails**：SQLGlot AST 检查、生产模式 LIMIT 注入，以及 SQLite 只读连接和 Authorizer 底层权限限制。
- **Execution & Self-healing**：只读执行、超时中断、结果截断标记；执行错误进入 Reflection 重试环。
- **Graph-level HITL**：LangGraph interrupt() / Command(resume=...) 节点机制已存在，但目前没有 HTTP API 或 UI 来承接用户审批。
- **Evaluation**：BIRD Mini-Dev EX 跑批和 Schema Recall 评测脚本。
- **Persistence**：open_memory() 封装 PostgreSQL Checkpointer 与 Store；是否启用向量索引取决于 Embedding 配置。

## 当前架构

~~~mermaid
flowchart TD
    Caller["Python 调用方 / BIRD 评测脚本"] --> Graph["build_graph()"]
    Graph --> Schema["Schema Linking 子图"]
    Schema --> Retrieval["BM25 + 可选 Vector + RRF + FK + FTS5"]
    Retrieval --> Workers["Send 并行 SQL Workers"]
    Workers --> Selector["Selector"]
    Selector --> Guard["SQLGlot AST Guard"]
    Guard -->|通过| Execute["SQLite mode=ro + Authorizer"]
    Guard -->|高危且非 eval_mode| HITL["LangGraph interrupt"]
    HITL -->|批准| Execute
    HITL -->|拒绝| End["结束"]
    Execute -->|错误 / 当前实现中的空结果| Reflect["Reflection"]
    Reflect --> Guard
    Execute -->|成功且非空| Insight["Insight + 可选 ECharts 配置"]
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
├── src/aegis_sql/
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

运行静态检查和单元测试：

~~~bash
uv run ruff check .
uv run pytest -q
~~~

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

**目前没有 uv run aegis-sql 的 Agent/API 启动入口**：项目脚本仍是初始化占位函数。FastAPI 依赖虽然已声明，但应用、路由和服务生命周期尚未落地。

## 安全边界

- SQL AST 层只接受查询类语句。
- SQLite 执行使用 mode=ro，并安装 Authorizer：仅放行查询所需的 SELECT、READ、FUNCTION 和 RECURSIVE 操作；写入、DDL、ATTACH/DETACH、PRAGMA 和 load_extension 均被拒绝。
- 人工批准不能覆盖 SQLite Authorizer 的硬性拒绝规则。当前 HITL 只是图内中断机制，不是已完成的用户审批产品流程。

## 文档

- [系统设计与实现状态](docs/DESIGN.md)
- [当前任务清单](docs/TODO.md)
- [实验结果归档](docs/experiments/)

实验结果是历史运行记录，不等同于 CI 保证；正式对外引用前应使用当前代码、固定配置和可追溯的原始报告重新运行。
