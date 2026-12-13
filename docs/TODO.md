# AegisSQL 开发任务清单

> 更新：2026-12-13。这里只维护**尚未完成的工作**和近期优先级；已完成阶段的实现细节与实验数字分别放在 DESIGN 和 experiments 文档中。

## 当前状态

- [x] Python src 包布局、uv 锁文件与 Ruff / pytest 配置
- [x] SQLite FastMCP 工具：Schema、Value 采样、只读 SQL 执行
- [x] Schema / Value RAG：BM25、FTS5、RRF、外键扩展、可选 pgvector
- [x] LangGraph：SQL Worker、Selector、Guard、Reflection、Insight
- [x] 图内 HITL interrupt() / Command(resume=...) 原语（尚无 Web 审批 API）
- [x] PostgreSQL Checkpointer / Store 生命周期封装
- [x] BIRD EX 与 Schema Recall 评测脚本
- [x] SQLite Authorizer：查询执行入口默认拒绝非读取操作（PR #3）
- [x] Embedding API Key 默认值改为空字符串（PR #2）
- [x] GitHub Actions：锁定依赖安装、Ruff、pytest

## P1：先修复 Agent 正确性

按顺序逐项处理，每项独立测试、独立 PR。

- [ ] **Selector 的 eval_mode LIMIT 注入**：builder.py 关闭 Guard 的 LIMIT 注入，但 make_selector() 内部仍用默认 sql_hard_limit 调用 check_sql()。让 eval_mode 设置贯穿 Selector，并修正 limit=None 被 limit or 默认值吞掉的问题，确保 Gold SQL 对比不被改写。
- [ ] **Selector 候选等价判断不完整**：_preview() 只取最多 200 行，且 _rows_equal() 只比较行数据；应比较列结构、完整性、截断状态与结果行数。无法证明完整等价时，不要跳过 LLM Judge。
- [ ] **空结果被当作执行失败**：route_after_execute() 把 row_count == 0 当失败；应以执行错误/ok 状态判断 SQL 是否执行成功，空结果应允许作为合法答案返回。
- [x] **Schema 校验接入调用链**：Schema linker 将完整表列 Catalog 写入 AgentState；Selector 与 Guard 均传入 check_sql()。SQLGlot Scope Resolver 处理物理表、JOIN 别名、CTE、派生表和相关子查询，回归测试覆盖作用域与幻觉列。
- [ ] **评测结果截断处理**：eval_runner.py 对预测结果计算 EX 时需检查 truncated；被截断的结果不能直接当作完整结果集参与准确率比较。
- [ ] **Value Hints 跨表混淆**：retriever.py 目前以列名作为 value_hints 键；改为保留 table.column 作用域，并同步更新 Schema 渲染与 Prompt。
- [ ] **RAG Indexer 的 db_id 校验**：mcp_server 有 db_id 正则白名单，但 rag/indexer.py 的路径拼接入口应复用同一校验，避免未来外部输入造成路径越界。

## P1：测试与安全闭环

- [ ] **HITL 安全语义**：明确哪些只读查询可以进入人工复核；写操作、DDL、ATTACH 等 Authorizer 硬拒绝项必须直接终止，批准不能改变执行权限。
- [ ] **HITL 服务接入**：FastAPI 尚未实现。后续 API 必须绑定 task/thread、db_id 和待审 SQL；恢复后仍重新经过 Guard 与 SQLite Authorizer。
- [ ] **集成测试分层**：将不依赖 BIRD / PostgreSQL 的纯单元测试从模块级 skipif 中拆出；为 PostgreSQL + pgvector 和 BIRD 数据分别建立独立集成测试任务。
- [ ] **端到端图测试**：使用 Mock LLM 覆盖生成 → Guard → 执行 → Reflection → 成功，以及 interrupt → resume 的完整路径。

## P2：服务与产品化（等核心逻辑稳定后）

- [ ] FastAPI 应用入口与 lifespan：统一创建/关闭连接池、Checkpointer、Store 和 Graph。
- [ ] 查询 API、任务状态 API 与 SSE 事件协议。
- [ ] 审批详情、批准/拒绝与 Graph resume API。
- [ ] Langfuse Trace 接入。
- [ ] Next.js 工作台：会话、SQL、结果表格、图表和审批交互。
- [ ] README Demo、部署说明与真实运行截图。

## 研究与评测后续

- [ ] 对 G2 / G3 固定配置重复运行，报告均值与方差。
- [ ] 抽样分析 Bad Cases，区分 Schema 漏召回、Value 未对齐、SQL 逻辑错误和执行失败。
- [ ] 增加 Simple / Moderate / Challenging 难度拆分指标。
- [ ] 将当前历史实验复现为带 commit、数据集版本、模型、参数和原始 JSON 的可追溯报告。

## 开发约定

1. 一次只处理一个问题；先写回归测试，再改实现。
2. 每项工作使用独立分支和 PR，不直接推送 main。
3. 不因目录对称性创建空模块；新目录必须有明确职责。
4. 运行并记录实际验证命令：uv run ruff check .、uv run pytest -q；依赖真实数据/服务的集成测试另行说明。
5. 不提交 .env、BIRD 数据、索引缓存或大型评测原始产物。
