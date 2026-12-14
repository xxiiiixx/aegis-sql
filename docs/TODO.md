# AegisSQL 开发任务清单

> 更新：2026-12-14。这里只维护**尚未完成的工作**和近期优先级；已完成阶段的实现细节与实验数字分别放在 DESIGN 和 experiments 文档中。

## 当前状态

- [x] Python src 包布局、uv 锁文件与 Ruff / pytest 配置
- [x] SQLite FastMCP 工具：Schema、Value 采样、只读 SQL 执行
- [x] Schema / Value RAG：BM25、FTS5、RRF、外键扩展、可选 pgvector
- [x] LangGraph：SQL Worker、Selector、Guard、Reflection、Insight
- [x] 图内 HITL `interrupt()` / `Command(resume=...)` 原语；FastAPI 审批 / 恢复 API 已接入
- [x] PostgreSQL Checkpointer / Store 生命周期封装
- [x] FastAPI 应用工厂、lifespan、共享 Graph / Memory 初始化，以及健康检查、查询、状态、SSE、审批和数据库发现 API
- [x] BIRD EX 与 Schema Recall 评测脚本
- [x] SQLite Authorizer：查询执行入口默认拒绝非读取操作（PR #3）
- [x] Embedding API Key 默认值改为空字符串（PR #2）
- [x] GitHub Actions：锁定依赖安装、Ruff、Python 单元测试、PostgreSQL 集成测试，以及前端 TypeScript 检查、production build 和测试

## P1：先修复 Agent 正确性

按顺序逐项处理，每项独立测试、独立 PR。

- [x] **Selector 的 eval_mode LIMIT 注入**：Builder 将 eval_mode 传给 Selector；使用哨兵区分未传 limit（采用生产默认值）与显式 None（关闭注入），保留 limit=0。回归测试覆盖评测、生产和显式参数行为。
- [x] **Selector 候选等价判断不完整**：_preview() 保留列结构、返回行数、截断标记与执行错误；仅当两份完整结果的列结构、行数和数据一致，且排序语义一致时才跳过 LLM Judge。无 ORDER BY 按多重集合比较，有 ORDER BY 保留顺序；截断、失败或元数据未知时交给 Judge。
- [x] **空结果被当作执行失败**：route_after_execute() 仅根据 exec_error / ok 判断执行是否成功；ok=True 的零行结果进入 Insight，并在摘要 Prompt 中明确标记为“没有匹配记录”，不触发 Reflection。
- [x] **Schema 校验接入调用链**：Schema linker 将完整表列 Catalog 写入 AgentState；Selector 与 Guard 均传入 check_sql()。SQLGlot Scope Resolver 处理物理表、JOIN 别名、CTE、派生表和相关子查询，回归测试覆盖作用域与幻觉列。
- [x] **评测结果截断处理**：Strict EX 拒绝截断结果；Complete EX 排除截断或完整性未知的样本，并报告完整样本数与截断率（PR #15）。
- [x] **Value Hints 跨表混淆**：retriever.py 按 table.column 聚合真实值，并同步更新 Schema 渲染、Worker Prompt 与跨表同名列回归测试。
- [x] **RAG Indexer 的 db_id 校验**：build_index、load_docs、fts_search 在缓存路径访问或空查询提前返回前复用 dataset.validate_db_id()；非法 ID 不会进入索引缓存路径。

## P1：测试与安全闭环

- [x] **HITL 安全语义**：SELECT 直接只读执行；INSERT / UPDATE / DELETE 与普通表 CREATE / DROP / ALTER 仅在 SQL_WRITE_ENABLED_DB_IDS 白名单中的非 BIRD 数据库进入审批；批准后回 Guard 复核 SQL 与 db_id，再由独立事务执行器执行。BIRD、ATTACH / DETACH / PRAGMA、临时表及未支持 DDL 始终拒绝。
- [x] **HITL 服务接入**：`POST /api/v1/query/{thread_id}/approval` 只接受当前 Checkpointer 中的 thread_id、approval_id、db_id、待审 SQL 与操作类型全部匹配的中断；仅接收 approve / reject 决策，通过 `Command(resume=...)` 恢复，批准后继续经过 Guard 与 SQLite Authorizer，拒绝则结束且不执行 SQL。
- [x] **集成测试分层**：在 pytest 注册 `integration` / `bird` / `postgres` / `pgvector` 标记；纯单元测试独立运行，Selector Judge 测试改用可控预览而不再依赖 BIRD。GitHub Actions 分设纯单元测试与 PostgreSQL（pgvector 镜像）集成 Job，并收集资源测试清单；BIRD 与 BIRD + pgvector 测试提供独立标记及本地运行命令，保留测试级资源缺失跳过保护。
- [x] **HITL HTTP + Graph 端到端测试**：使用真实编译主图、Mock LLM、MemorySaver 和临时 SQLite，覆盖 HTTP 查询 → SQL 生成 → Guard → interrupt → approve / reject → Graph resume；批准验证 Guard 二次复核和真实 DELETE 提交，拒绝验证数据不变及重复审批被拒。
- [x] **自愈链路端到端测试**：使用真实 SQLite 的 ABS 整数溢出触发运行时执行错误，验证生成 → Guard → 执行失败 → Reflection → Guard → 修正 SQL 执行成功；另验证 `max_retry=1` 时只重试一次并进入 fallback，不会无限循环。HITL interrupt → resume 已由上面的 HTTP + Graph 集成测试覆盖。

## P2：服务与产品化（核心逻辑稳定后的工作）

- [x] FastAPI 应用入口与 lifespan：统一创建 / 关闭连接池、Checkpointer、Store 和 Graph；提供 GET /health。
- [x] 查询 API：`POST /api/v1/query` 调用现有 LangGraph；`GET /api/v1/query/{thread_id}` 读取 Checkpointer 状态。
- [x] **SQLite 数据库发现 API**：`GET /api/v1/databases` 扫描配置的数据集目录，返回具有匹配 `.sqlite` 文件的数据库 ID；Next.js 工作台通过下拉框选择数据库（PR #30）。
- [x] **SSE 事件协议与流式推送**：新增 `GET /api/v1/query/{thread_id}/events`，通过 LangGraph `astream_events(version="v2")` 推送节点开始 / 完成、审批等待 / 决定和查询终态；支持 `Last-Event-ID` 重放、256 条进程内事件缓冲及 checkpoint 快照 resync。审批等待期间保持连接，恢复后继续推送；不改变现有 HITL 安全校验。当前为节点级事件，不包含 LLM Token 级流式输出。
- [x] 审批详情、批准 / 拒绝与 Graph resume API（PR #21，已合并）。
- [x] **Next.js 工作台基础版**：独立 `frontend/` 提供会话 Thread 恢复、数据库自动发现与选择、查询提交、节点级 SSE、SQL / 结果表格、摘要和 HITL 审批界面。GitHub Actions 已运行 npm ci、TypeScript 检查、production build 和 Node 内置测试（4 passed）。
- [x] **ECharts 图表渲染**：工作台使用按需加载的 ECharts 渲染后端生成的柱状图配置，保留 JSON 查看；支持容器尺寸变化和组件卸载清理。
- [ ] **工作台 Demo 与真实运行截图**：README 已有本地启动说明和 API 调用示例；仍需补充真实工作台查询、结果展示和审批流程的演示及截图。
- [ ] **生产部署说明**：目前文档覆盖本地开发启动，不包含完整的生产部署流程、配置与运维说明。
- [ ] **身份认证与访问控制**：FastAPI / 工作台尚无用户身份认证；当前仅适合本机回环访问，不应暴露到不可信网络。
- [ ] **后台查询任务恢复**：查询任务目前运行在 FastAPI 进程内的 asyncio 后台任务中；服务重启不会自动恢复尚未完成的查询。Checkpointer 保存图状态，但不等同于后台任务队列。
- [ ] Langfuse Trace 接入。

## 研究与评测后续

- [ ] 对 G2 / G3 固定配置重复运行，报告均值与方差。
- [ ] 抽样分析 Bad Cases，区分 Schema 漏召回、Value 未对齐、SQL 逻辑错误和执行失败。
- [ ] 增加 Simple / Moderate / Challenging 难度拆分指标。
- [ ] 将当前历史实验复现为带 commit、数据集版本、模型、参数和原始 JSON 的可追溯报告。

## 开发约定

1. 一次只处理一个问题；先写回归测试，再改实现。
2. 每项工作使用独立分支和 PR，不直接推送 main。
3. 不因目录对称性创建空模块；新目录必须有明确职责。
4. 运行并记录实际验证命令：`uv run ruff check .`、`uv run pytest -q`；依赖真实数据 / 服务的集成测试另行说明。
5. 不提交 .env、BIRD 数据、索引缓存或大型评测原始产物。
