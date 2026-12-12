# 📋 AegisSQL 工程开发任务清单 (TODO)

> **工作流约定**：每完成一个子任务并验证通过后，将总表中的 `⬜` 更新为 `✅`；开发全程使用 `uv run ...` 执行命令。

---

## 第一部分：任务总表

| 阶段 | 任务编号 | 任务名称 | 对应产出 / 文件 | 状态 |
| :--- | :---: | :--- | :--- | :---: |
| **Phase 0**<br/>初始化与底座 | 0.1 | 技术选型、三层 RAG 与系统架构设计定稿 | `docs/DESIGN.md` | ✅ |
| | 0.2 | `uv init aegis-sql` 原生 `src/` 包目录初始化 | `pyproject.toml`, `src/aegis_sql/` | ✅ |
| | 0.3 | 依赖安装、环境变量配置与 `pgvector` 单容器启动 | `docker-compose.yml`, `.env` | ✅ |
| **Phase 1**<br/>数据与基础设施 | 1.1 | BIRD Mini-Dev 数据集下载与只读连通性校验（正式脚本待补） | `data/bird_mini_dev/`, `evals/download_bird.py`(待补) | ✅ |
| | 1.2 | `sqlglot` AST 安全护栏与单元测试 | `src/aegis_sql/guardrails/ast_checker.py`, `tests/test_ast_checker.py` | ✅ |
| | 1.3 | 基于 FastMCP 的 SQLite 只读工具服务端 | `src/aegis_sql/mcp_server/sqlite_server.py`, `tests/test_mcp_server.py` | ✅ |
| **Phase 2**<br/>RAG 与双层记忆 | 2.1 | Schema 元数据索引与 SQLite FTS5 值索引离线构建 + 向量通道 | `src/aegis_sql/rag/indexer.py`, `rag/vector.py`, `rag/fusion.py`, `tests/` | ✅（向量用占位嵌入） |
| | 2.2 | BM25 + Embedding 混合检索 (RRF + 外键扩展) + 表召回率评测 | `src/aegis_sql/rag/retriever.py`, `evals/recall_eval.py`, `tests/test_retriever.py` | ✅ |
| | 2.3 | `AsyncPostgresSaver` 与 `AsyncPostgresStore` 持久化封装 | `src/aegis_sql/config.py`, `src/aegis_sql/memory.py`, `tests/test_memory.py` | ✅ |
| **Phase 3**<br/>LangGraph 核心图 | 3.1 | 定义主图 `AgentState`、子图 `SchemaState` 与 Reducer | `src/aegis_sql/graph/state.py`, `graph/builder.py`, `tests/test_graph_state.py` | ✅ |
| | 3.2 | 实现 Schema & Value RAG 检索子图 | `src/aegis_sql/graph/subgraphs/schema_linking.py`, `tests/test_schema_linking.py` | ✅ |
| | 3.3 | 实现多策略 SQL Worker (`Send` 并行) 与 Selector 节点 | `src/aegis_sql/graph/nodes/generators.py`, `tests/test_generators.py` | ✅ |
| | 3.4 | 实现 HITL (`interrupt`)、执行校验与自愈修复环 | `graph/nodes/guard_exec.py`, `graph/nodes/reflection.py`, `graph/edges.py`, `tests/test_guard_exec.py` | ✅ |
| | 3.5 | 实现归因洞察 / ECharts 节点与完整图编译 | `graph/nodes/insight.py`, `graph/builder.py`, `tests/test_insight.py` | ✅ |
| **Phase 4**<br/>评测与消融实验 | 4.1 | 编写 BIRD Mini-Dev 异步评测跑批引擎 (EX / SRR) | `evals/eval_runner.py`, `tests/test_eval_runner.py`, `evals/reports/` | ✅ |
| | 4.2 | 完成 G0 ~ G3 四组消融实验并回填 `docs/DESIGN.md` | `evals/reports/ablation-*`, `docs/DESIGN.md` | ✅ |
| | 4.3 | Bad Case 人工抽样归因并针对性调优 Prompt / RAG | `evals/reports/` | ⬜ |
| **Phase 5**<br/>全栈服务与前端 | 5.1 | FastAPI 异步 SSE 流式接口、HITL 恢复与时间旅行接口 | `main.py`, `api/chat.py`, `api/runs.py` | ⬜ |
| | 5.2 | 接入 Langfuse Cloud 全链路 Trace 监控 | `src/aegis_sql/graph/builder.py` | ⬜ |
| | 5.3 | Next.js 前端工作台 (状态树 / HITL 弹窗 / ECharts / 回溯) | `frontend/src/` | ⬜ |
| **Phase 6**<br/>测试与面试包装 | 6.1 | 编写 Mock LLM 图流转集成测试 & `ruff` 全量规范检查 | `tests/test_graph_flow.py` | ⬜ |
| | 6.2 | 完善 `README.md`、导出架构图并录制 2 分钟演示视频 | `README.md` | ⬜ |

---

## 第二部分：各阶段实现细节与避坑指南

### Phase 0：工程初始化与底座配置
* **0.3 依赖与基础设施配置**
  * **核心任务**：创建 `docker-compose.yml`（镜像 `pgvector/pgvector:pg18`，设置 `mem_limit: 1g`，验证通过后再下压 512m）和 `.env`；在 `pyproject.toml` 末尾配置 `[tool.pytest.ini_options]` 与 `[tool.ruff]`。
  * **MacBook Air 建议**：安装并启动 **OrbStack** 后运行 `docker compose up -d`；`docker/pg-init/01-vector.sql` 会在首次建库时自动 `CREATE EXTENSION vector`，无需手动执行。
  * **⚠️ PG18+ 镜像的挂载点变了**：数据卷必须挂到 `/var/lib/postgresql`（**不能**挂 `/var/lib/postgresql/data`），否则容器启动即报 “there appears to be PostgreSQL data in /var/lib/postgresql/data (unused mount/volume)” 并不断重启。
  * **验收标准**：`docker compose ps` 显示 `healthy`；`SELECT extversion FROM pg_extension WHERE extname='vector'` 返回 `0.8.7`；`AsyncPostgresSaver.setup()` 与 `AsyncPostgresStore.setup(index={"dims":1024,...})` 能建出 `checkpoints` / `store_vectors` 等 8 张表且能读写；`uv run ruff check .` 全绿。

---

### Phase 1：数据底座、安全护栏与 MCP 服务
* **1.1 BIRD Mini-Dev 数据集下载与只读连通性校验（已落地；正式脚本 `evals/download_bird.py` 待补）**
  * **实际来源（双源，各管一半）**：
    * **题（500 条，权威版）**：HuggingFace `birdsql/bird_mini_dev` → `data/mini_dev_sqlite.jsonl`，`sha256=926af2a0d1b4…`（与同目录 `manifest.json` 登记值一致）。字段：`question_id / db_id / question / evidence / SQL / difficulty`。
    * **库（11 个 `.sqlite`）**：阿里云 OSS `https://bird-bench.oss-cn-beijing.aliyuncs.com/minidev.zip`（`Content-Length: 800,943,648`，`Last-Modified: 2024-06-20`），解压后落到 `data/bird_mini_dev/minidev/MINIDEV/`，**1.4GB**。
  * **目录事实**：`minidev/MINIDEV/dev_databases/<db_id>/<db_id>.sqlite`；每库另有 `<db_id>.sql`（DDL）与 `database_description/*.csv`（人工列说明）；同目录 `dev_tables.json` 是全库 schema 元数据（2.1 的 Schema RAG 语料）。压缩包内 `MINIDEV_mysql`(999M)/`MINIDEV_postgresql`(958M) 已删除，只留 SQLite。
  * **⚠️ 编号体系差异（关键）**：2026 版题库把 id **重新编号为 0–499**（500 个、唯一、无重复题干）；OSS 包内的旧版 `mini_dev_sqlite.json` 用 BIRD dev 原始 id（**5–1533 且只有 498 个唯一值，存在 2 个重复 id**）。两版按 id 完全不可对齐（按题干对齐也只有 13/500 逐字相同）。→ **评测只认 `mini_dev_sqlite_2026.jsonl`**；旧版仅作差异对照；任何持久化（断点续跑 / 报告缓存 / few-shot 记忆）必须把版本折进键：`f"{release}:{question_id}"`。
  * **⚠️ 库版本核对法**：2026 官方库只以 Docker 镜像发布（`3036197201/bird-mini-dev-sqlite:harbor-minidev1024-r1-<db>-<hash>-<base>`），**tag 里的 12 位即库文件 sha256 前 12 位**。实测 10/11 与 OSS 版逐字节相同；`toxicology` 官方版哈希 `4df4094208e0`（比旧库多一张 `element` 表；`atom.element` 列两版都有，题目引用的是该列、不引用该表），已由镜像 `/opt/dii/seed.sqlite` 取出替换，旧库留 `toxicology_2024.sqlite.bak` 对照。
  * **验收标准（已达成）**：11/11 库哈希与官方 tag 一致；500 条 Gold SQL 在对应库上执行 **报错 0 / 空集 0**（21.9s）；`toxicology` 32 题在新库上 **0 报错**；每题 `db_id` 均有同名库文件。
  * **避坑**：APFS 大小写不敏感，`MINIDEV` 与 `minidev` 是同一路径，**不要把 `MINIDEV` 提到 `data/bird_mini_dev/` 同级**（`mv` 报 identical）；数据根固定为 `data/bird_mini_dev/minidev/MINIDEV`。
* **1.2 `sqlglot` AST 静态安全护栏 (`src/aegis_sql/guardrails/ast_checker.py`)**
  * **实现细节**：
    1. 使用 `sqlglot.parse(sql, read="sqlite")` 取**语句列表**：`len != 1` 直接拦截（分号多语句注入）；单条再判根节点白名单；`ParseError` 直接拦截并返回具体错误行列号给自愈节点。
    2. **白名单校验**：仅允许根节点为 `exp.Select` / `exp.SetOperation`（`Union`/`Intersect`/`Except` 的共同父类）；`WITH ... SELECT` 的根仍是 `Select`（`exp.With` 不会当根），`exp.Block`（多语句）一律拒；一旦发现 `exp.Insert`、`exp.Update`、`exp.Delete`、`exp.Drop`、`exp.Alter`、`exp.Attach` 等直接标记 `is_high_risk = True` 并说明原因。
    3. **防全表爆炸**：先查 `ast.args.get("limit")`；**为 None 时**才用 `ast.limit(100)` 注入 `LIMIT 100`（`.limit()` 会覆盖已有 LIMIT，如 `LIMIT 5` → `LIMIT 100`，无脑注入会改坏原题语义导致 EX 误判）。评测模式下可配置关闭，生产展示模式强制开启。
    4. **表列存在性预检**：提取 `ast.find_all(exp.Table)` 与 `exp.Column`，与已知 Schema 比对，提前揪出 LLM 编造的幻觉列名（无需等到查库）。
  * **验收标准（已达成）**：`tests/test_ast_checker.py` **12 个单测全部通过**（覆盖正常聚合、分号注入、LIMIT 补齐、已有 LIMIT 不被改写、UNION、CTE、幻觉列、写操作高危、PRAGMA 高危、语法错误定位，以及两条真实数据踩出来的回归用例）。
  * **现实检验（关键）**：用 11 个真实 BIRD 库的 `sqlite_master` schema 回放 **500 条 Gold SQL，误杀 0/500**。过程中修掉两类误判并固化为回归测试：①CTE 输出别名（`COUNT(*) AS n`）被当成幻觉列；②同一别名跨作用域重名（CTE 内 `JOIN client c` 与外层 `cards96 c`），会把 `c.n_cards` 错判成 `client.n_cards`。
* **1.3 FastMCP 数据库服务端 (`src/aegis_sql/mcp_server/sqlite_server.py`)**
  * **实现细节**：基于独立包 `fastmcp 2.14.7` 的 `FastMCP` 构建本地 stdio MCP Server；客户端侧用 `MultiServerMCPClient`（`langchain-mcp-adapters 0.3.2`）的 `get_tools()` 把 Tool 转成 LangChain Tool 供节点调用。暴露三个标准 Tool：
    1. `get_database_schema(db_id: str, tables: list[str] | None)`：返回格式化 DDL（含表名、字段类型、主外键关系及 `dev_tables.json` 里的中文/英文业务描述）。
    2. `sample_table_values(db_id: str, table: str, columns: list[str], query_terms: list[str] | None, limit: int = 10)`：值采样 + 大小写不敏感模糊匹配（FTS5 版留到 2.1），返回真实枚举值。
    3. `execute_readonly_sql(db_id: str, sql: str, timeout_sec: float = 5.0, max_rows: int = 100)`：使用 `sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)` 严格只读连接，配合 `conn.set_progress_handler()` 实现超时强杀（防止笛卡尔积卡死），返回行数默认截断到 100 并带 `truncated` 标记。
  * **实现时的三个决定（与文档原文的差异）**：
    * **FTS5 值匹配推迟到 2.1**：1.3 的 `sample_table_values` 先用大小写不敏感 `LIKE` 采样，伴生 FTS5 索引属于离线索引构建（2.1），避免服务端带出一个需要预热的状态。
    * **外键来源双轨**：BIRD 多数 sqlite 没建真外键，先读 `PRAGMA foreign_key_list`，为空时回退 `dev_tables.json` 的官方关系（实测 `financial` 能正确产出 `disp.client_id → client.client_id` 这类关系）。
    * **工具注册方式**：`fastmcp 2.14` 的 `@mcp.tool` 装饰器会把名字替换成 `FunctionTool`（不可直接调用），故改成`mcp.tool(fn)` 显式注册，函数本体保持可被单测直接调用。
  * **安全约束（已在测试中固定）**：`db_id` 正则白名单 `^[a-z0-9_]+$` 且文件必须存在（`../../etc` 被拒）；表名/列名先与 `PRAGMA table_info` 比对再拼 SQL（防注入）；只读 URI 让 `DELETE` 直接报 `attempt to write a readonly database`。
  * **验收标准（已达成）**：`tests/test_mcp_server.py` **8 个测试全通过**（结构/值对齐/正常执行/写拒绝/截断/超时中断/路径穿越/ MCP 协议层三工具可见）；实测 `execute_readonly_sql` 跑 BIRD 第 0 题金标 SQL 返回 `0.9049`（12.2ms），慢查询在 0.05s 超时被中断；`python -m aegis_sql.mcp_server.sqlite_server` 可 stdio 启动并干净退出。

---

### Phase 2：三层混合 RAG 与双层记忆模块
* **2.1 离线索引构建 (`src/aegis_sql/rag/indexer.py`)**
  * **Schema 索引**：为 11 个库中每张表生成“表语义文档”（表名 + 字段名 + 字段解释 + 示例值），调云端 Embedding API 向量化后缓存到本地 JSON/Numpy（避免每次启动重复调 API 烧钱），同时构建内存 `BM25Okapi` 索引。
  * **FTS5 值索引**：针对各表中文本型列（`TEXT` / `VARCHAR`）且非超长描述的字段，抽取去重后的列值写入独立的伴生索引库（`data/index_cache/{db_id}_fts.sqlite`，避免污染原只读数据集），使用 `unicode61` 分词支持大小写不敏感前缀匹配（`trigram` 留作中文扩展）。
  * **落地形态（`src/aegis_sql/rag/indexer.py`）**：
    * `build_index(db_id, force)` → 表语义文档（表名 + 列名 + `database_description` 人工说明）+ 伴生 FTS5；产物落 `data/index_cache/<db>.json` 与 `<db>_fts.sqlite`，**不污染只读数据集**。
    * `bm25_search(db_id, query, top_k)`：`BM25Okapi` 打分排序，语料是每张表一段文本。
    * `fts_search(db_id, terms, limit)`：`"term"*` 前缀 + OR 拼查询，按 `rank` 返回 `{table, column, value}`。
    * 采样护栏：每列最多扫 2000 行、去重后最多留 200 个值、单值超 200 字符不入索引——避免 597MB 的库把离线构建拖成分钟级。
  * **实测（已达成）**：11 个库全部构建，合计 **31,129 条值索引**、总耗时 **1.8s**；缓存 3.5MB；`tests/test_indexer.py` **6 个测试通过**（构建/缓存命中/BM25 排序/值检索/未知库/非 UTF-8 回退）。
  * **踩坑记录**：`database_description/*.csv` 里有 **Windows-1252 字节**（0x95），直接 `utf-8-sig` 解码会 `UnicodeDecodeError` → 已加 `utf-8-sig → cp1252 → latin-1` 回退，并同步修掉 1.3 MCP Server 里同源的读取逻辑。
  * **向量通道（`src/aegis_sql/rag/vector.py`，已接通）**：
    * `build_vector_index(db_id, store)` 把同一批表文档写进 `("schema", db_id)` 命名空间，由 `AsyncPostgresStore` 在写入时自动向量化并落 `store_vectors`（HNSW + cosine）。
    * `vector_search(store, db_id, query, top_k)` 走 `store.asearch` 返回 `{table, score, text}`。
    * `hashing_embed()`：**占位嵌入**（token → sha256 → 定维加符号 → L2 归一化）。它只保证“同词命中”，**不具备语义能力**，仅用于在没 Key 时把流水线接通与跑测试；配置 `EMBEDDING_API_KEY/BASE_URL` 后 `build_index_config()` 会自动换成真实 `OpenAIEmbeddings`，调用方零改动。
    * `rrf_fuse(ranked_lists, k=60)`：多路名次取倒数相加，BM25 与向量分数尺度不同也能直接融合（2.2 用）。
  * **向量部分实测**：`tests/test_vector.py` **4 个测试通过**（占位嵌入确定性+归一化、写入 pgvector 后 Top-1 命中 `satscores`、命名空间隔离、RRF 融合）；库内 `store_vectors=9` 行、前缀 `schema.california_schools`。
  * **⚠️ 占位嵌入的边界**：`hashing_embed` 下的“语义召回”只等于词面重合，不能当语义效果汇报；**已保留它供离线测试**（无 Key 也能跑 `tests/test_vector.py`）。
  * **真实嵌入已接入（2026-12-09 验证）**：provider = SiliconFlow，model = `BAAI/bge-m3`，实测 **1024 维 / 单次 ~590ms / HTTP 200**；`build_index_config()` 会自动把 `EMBEDDING_BASE_URL` 尾部多余的 `/embeddings` 剥掉（否则 `OpenAIEmbeddings` 会拼成 `/embeddings/embeddings` → 404），并补了回归测试。
  * **语义检索实测（清掉占位向量后重建）**：
    | 查询（刻意避开表名词面） | Top-1 | 分数 |
    | :--- | :--- | :--- |
    | students' standardized test performance | `satscores` | 0.522 |
    | how many children qualify for subsidized meals | `frpm` | 0.470 |
    | school district information | `schools` | 0.599 |
    三者全部命中人工判断的正确表，说明语义通道真实生效（对比占位嵌入 `satscores` 仅 0.211 且依赖词面重合）。
* **2.2 混合检索器 (`src/aegis_sql/rag/retriever.py`)**
  * **实现细节**：
    1. **双路召回 + RRF**：对用户提问同时跑 BM25 与 Cosine 向量检索，采用公式 $\text{Score}(t) = \frac{1}{60 + r_{\text{bm25}}(t)} + \frac{1}{60 + r_{\text{vec}}(t)}$ 融合排序取 Top-$K$ 张表。
    2. **外键 1-hop 扩展**：解析库的外键拓扑图，若召回表 A 引用了表 B，自动将 B 纳入候选，解决多表 `JOIN` 漏表问题。
    3. **列值对齐**：用轻量 LLM 提取或正则/关键词切分出提问中的实体短语，查伴生 FTS5 索引，返回 `字段名 -> 最匹配的 3 个真实库值`。
  * **落地形态（`src/aegis_sql/rag/retriever.py`）**：
    * `retrieve(db_id, question, store, top_k=5)` → `RetrievalResult(tables, value_hints, debug)`；两路召回 → `rrf_fuse` → 外键扩展 → 值对齐（走 2.1 的 FTS5）。
    * 外键扩展是 **按问题相关性择优的贪心 BFS（1~2 跳）**，不是简单 1-hop 取字典序——实测 financial #234 需要 `account→disp→client` 两跳，formula_1 #241 的 `drivers` 会被 `qualifying` 按字母序挤掉。
    * 默认候选上限：融合 top-5 + 最多 5 张外键补表 = **≤10 张表**（可调 `max_add`）。
  * **评测脚本 `evals/recall_eval.py`**：用 `sqlglot` 从 Gold SQL 解析真实表集合，统计“金标表是否全部落在候选里”。
  * **实测（500 题，40 次并发内 36s，embedding 0 失败）**：

    | 策略 | Recall@5 | Recall@8 |
    | :--- | ---: | ---: |
    | BM25 单路 | 83.8% | 96.0% |
    | 向量单路 | 78.4% | 93.0% |
    | RRF 融合 | 82.6% | 97.2% |
    | RRF+外键（按位次） | 82.6% | 97.8% |
    | **最终候选集（top-5+外键补表）** | **99.6%** | — |

    可分辨子集（库表数 > 5，319 题）：BM25 75.2/94.4，向量 66.1/89.0，RRF 72.7/95.6，最终候选集同样 99.6%。
  * **已知短板（诚实记录）**：仅 2/500 未被覆盖，都是 `formula_1`（13 张表）的题（qid 240、293），候选上限 10 张时刚好缺表；把 `max_add` 调到 8（候选 ≤13）即可 100%，代价是 Prompt 里的 DDL 变长，按需权衡。
  * **评测过程修掉的 4 个坑**：①金标表名小写化后与 `Country`/`Patient` 这类大写表名比对 → 假 0%；②融合只取 top-5 导致 @8 与 @5 相同；③外键补表按字典序会挤掉真正需要的表；④只做 1 跳时 financial #234 补不到 `client`。
* **2.3 PostgreSQL 双层记忆封装 (`memory.py`)**
  * **关键避坑点**：3.2.1 已内置该配置——`AsyncPostgresSaver.from_conn_string()` 内部直接 `AsyncConnection.connect(..., autocommit=True, prepare_threshold=0)`，`AsyncPostgresStore.from_conn_string()` 建池时同样写入 `{"autocommit": True, "prepare_threshold": 0}`；**只有自建 `AsyncConnectionPool` 时才需手传这两个 kwargs**，否则 `await checkpointer.setup()` 会报事务块错误。另注意：saver 的 `from_conn_string` 产出的是**单连接**（非池），需要池就自己建并传 `AsyncPostgresSaver(conn=pool)`。`AsyncPostgresStore` 初始化时传 `index={"embed": embeddings, "dims": 1024}` 开启 `pgvector` 语义检索。
  * **落地形态（`src/aegis_sql/memory.py`）**：
    * `open_memory()` 是 async context manager：建**一个** `AsyncConnectionPool`（`autocommit=True, prepare_threshold=0, row_factory=dict_row`），saver 与 store **共用同一个池**，退出时统一 `pool.close()`，避免每请求各建一个池。
    * `build_index_config()` 决定要不要向量索引：没配 `EMBEDDING_API_KEY/BASE_URL` 时返回 `None`（store 退化为纯 KV，功能不残缺）；配了才构造 `OpenAIEmbeddings` 并给 `dims`。
    * 配置统一走 `src/aegis_sql/config.py` 的 `Settings`（pydantic-settings，读 `.env`，字段名大小写不敏感）。
  * **验收标准（已达成）**：`tests/test_memory.py` 3 个测试通过——配置读取、无 Key 时索引降级、checkpoint 写入 + `aget_state_history` 读回 + store `aput/aget` + 退出后 `pool.closed is True`；全仓 `uv run pytest` **23 passed**、`ruff` 全绿。实测库内已累计 `checkpoints=12`、`store=2` 行。

---

### Phase 3：LangGraph 核心状态机编排（核心重点）
* **3.1 状态设计 (`src/aegis_sql/graph/state.py`)**（已实现）
  * **落地形态**：`AgentState` / `SchemaState` / `SQLCandidate` 全部用 `TypedDict`（不是 dataclass），保证 checkpoint 能被序列化；`candidate_sqls` 用 `operator.add` 归约，多个 SQL Worker 并行写入不会互相覆盖。
  * **`new_state(db_id, user_query)`**：统一构造初始状态（空候选、retry=0、guardrail 未过），避免各调用方各拼字典。
  * **`build_graph(checkpointer, store, eval_mode)`**：3.1 阶段只有 `init` 节点（去空白 + 写 HumanMessage），`eval_mode` 先占位，3.4 接 HITL 时无需改调用方签名。
  * **验收（已达成）**：`tests/test_graph_state.py` **6 个测试通过**——初始默认值、入口节点规整、图可编译可执行、`candidate_sqls` 归约合并、`messages` 追加、挂 `MemorySaver` 后 `aget_state` 能读回；全仓 `uv run pytest` **46 passed**、`ruff` 全绿。
  * **主图 `AgentState` (`TypedDict`)** 核心字段：
    * `messages: Annotated[list[AnyMessage], add_messages]`（多轮对话历史，配合自定义裁剪节点保留最近 $N$ 轮）
    * `db_id: str` / `user_query: str` / `rewritten_query: str`
    * `recalled_knowledge: list[str]`（来自 Store 的业务口径 & Few-Shot SQL）
    * `linked_schema: str` / `value_hints: dict[str, list[str]]`
    * `clarified_rules: list[str]`（HITL 确认后的口径）
    * `candidate_sqls: Annotated[list[SQLCandidate], operator.add]`（**关键**：供 `Send` API 多路 Worker 并行归约合并！）
    * `selected_sql: str` / `guardrail_passed: bool` / `exec_result: dict` / `exec_error: str | None`
    * `retry_count: int`（上限 3）
    * `insight_summary: str` / `echarts_option: dict | None`
* **3.2 Schema & Value RAG 子图 (`subgraphs/schema_linking.py`)**（已实现）
  * **子图结构**：`retrieve`（调 2.2 混合检索 → tables/value_hints/debug）→ `render`（按表取 DDL，渲染 `linked_schema`）→ END；子图用私有 `SchemaState`，只把 `linked_schema` 与 `value_hints` 交回主图。
  * **主图接线**：`init → schema_link → END`；`build_graph(checkpointer, store, eval_mode)` 把同一个 store 同时用于编译与子图。
  * **`render_linked_schema()`**：每表一行 `TABLE 名(列 类型 PK, …)` + 外键注释（≤2 条）+ 值提示（≤3 列、每列 3 值），控制 token 与噪声。
  * **验收（已达成）**：`tests/test_schema_linking.py` **4 个测试**（渲染格式 / 无 store 退化 BM25 / 主图写回 linked_schema 与 value_hints / 有 store 时两路召回出现）；实测 financial #234 输出 `linked_schema` 1,349 字符、含 8 张表与 `A2 ∈ ['Tabor']`；全仓 **50 passed**、ruff 全绿。
  * **注意**：`schema_link` 是异步节点，主图必须用 `ainvoke/astream` 驱动；同步 `invoke` 会报错。
  * **设计要点**：使用独立私有状态 `SchemaState`，内部串联 `实体抽取 -> 混合表召回 + 外键扩展 -> FTS5 值对齐`，对外只暴露 `linked_schema` 和 `value_hints`，避免子图中间噪声污染主图 Checkpoint。
* **3.3 多路并行与优选 (`nodes/generators.py` & `edges.py`)**（已实现）
  * **扇出**：`fanout_sql_workers()` 返回两个 `Send`（`decompose` 拆解式 / `execution_plan` 执行计划式），把 db_id、问题、linked_schema、value_hints 一起带进 Worker。
  * **Worker**：`make_sql_worker(llm)` 拼 prompt（表结构 + 值提示 + 问题 + 策略）→ 调模型 → `extract_sql()` 从代码块/纯文本里抠 SQL → 写回 `candidate_sqls`（靠 `operator.add` 归约）。
  * **Selector**：`make_selector()` 先跑 1.2 的 `check_sql` 过滤（写操作/多语句/幻觉列），合法候选优先；一条都不合法时把 `high_risk_reason` 写进状态，供 3.4 触发 HITL。
  * **主图接线**：`init → schema_link → (Send×2) sql_worker → selector → END`；`build_graph(..., llm=...)` 传模型才启用生成，不传则图停在 schema_link，方便离线测试。
  * **实测（真实模型）**：`deepseek-v4.1-flash`（本地代理 127.0.0.1:8788）跑 BIRD 第 0 题，两路各出一条 SQL，Selector 选中 decompose 版本，护栏通过，执行结果 `0.904907975460123` 与金标 `0.9049079754601227` **仅末位浮点差**。
  * **由此发现的 4.1 必须处理的问题**：EX 判定不能直接比字符串/浮点原值，必须按 DESIGN 的约定做 `round(x, 4)` 容差，否则会误判为不相等。
  * **验收（已达成）**：`tests/test_generators.py` **4 个测试**（SQL 抽取、Send 扇出、Selector 合法优先/高危标记、假模型端到端两条候选 + 选中 + 注入 LIMIT）；全仓 **54 passed**、ruff 全绿。
  * **扇出逻辑**：条件边 `fanout_sql_workers(state)` 返回 `[Send("sql_worker", {"strategy": "decompose", ...}), Send("sql_worker", {"strategy": "execution_plan", ...})]`。
  * **优选节点 (`selector_node`)**：先用 `sqlglot` 过滤掉语法解析失败的候选；若多条均合法且结果不同，让 LLM（或结合轻量预执行结果一致性投票）选出逻辑最严谨的一条。
* **3.4 HITL 挂起与自愈环 (`guard_exec.py` & `reflection.py`)**（已实现）
  * **节点**：`guard_node`（跑 1.2 护栏并注入 LIMIT）→ `execute_node`（调 1.3 MCP 只读执行，5s 超时 / 100 行截断）→ `reflect`（LLM 带错误与表结构重写）→ **回流 guard**；`fallback_node` 在重试耗尽时给出可读结论占位。
  * **路由**：`route_after_guard`（通过→execute；高危且非批跑→hitl；高危且 eval_mode→直接终止）、`route_after_hitl`（仅批准才执行）、`route_after_execute`（成功→success；失败/空集且 retry<3→reflect；否则 fallback）。
  * **硬约束**：`reflect → guard` 是固定边，反思后的 SQL 必须重新过护栏，不能直接执行（防止模型“修正”出一条 DELETE）。
  * **HITL**：`interrupt({"type": "approve_sql", "sql": ..., "reason": ...})` 挂起，`Command(resume={"approved": bool})` 恢复；`eval_mode=True` 时不挂起，保证 500 题批跑不会卡住。
  * **实测（真实模型 + 真实库）**：BIRD 第 0 题，护栏通过 → 执行返回 1 行 `0.904907975460123`，20.8ms，`retry_count=0`；假模型端到端验证了“两路都写错列 → 执行报错 → 反思修正 → 成功”与 HITL 拒绝两条路径。
  * **验收（已达成）**：`tests/test_guard_exec.py` **8 个测试**（护栏注入/拦截、执行成功与报错、两种路由、eval_mode 差异、反思计数、假模型自愈闭环、HITL 中断与拒绝）；全仓 **62 passed**、ruff 全绿。
  * **口径澄清节点**：由轻量判断节点检测提问是否含模糊业务词且 Store 未命中；若命中，调用 `choice = interrupt({"type": "clarify_metric", "term": ..., "options": ...})`，恢复后将用户选择存入 `AsyncPostgresStore`（实现“问一次，永久记住”）。
  * **高危审批节点**：当 `ast_checker` 标记为高危或全表大查询时，调用 `approval = interrupt({"type": "approve_sql", "sql": ..., "reason": ...})`。
  * **自愈环 (`reflection_node`)**：当沙箱执行报 Error 或返回空结果时，将 `sql + exec_error + 相关表前 3 行采样数据` 注入反思 Prompt，生成修正 SQL 后**必须重新路由回 `guardrail` 节点**再执行（严禁绕过安全护栏）。
* **3.5 图编译 (`builder.py`)**（已实现）
  * **洞察节点** `graph/nodes/insight.py`：`make_insight_node(llm)` 把问题 + SQL + 结果（最多 20 行）交给模型写 2~3 句中文结论；ECharts 配置由 `build_echarts_option()` 按结果形状决定（单值 → 不画；两列且第二列全数值、≤50 行 → 柱状图；其余交表格）。
  * **完整图**：`init → schema_link → (Send×2) sql_worker → selector → guard → [hitl] → execute → {success: insight → END | reflect → guard | fallback → END}`；`build_graph(checkpointer, store, llm, eval_mode)` 是唯一入口，不传 llm 时只做检索（离线测试用）。
  * **实测（真实模型）**：BIRD 第 0 题结论「5–17 岁免费餐资格率最高 0.9049，约 90.49%」；第 234 题结论「Tabor 分行截至 1996-12-31 共 37 个账户，账户 7606 峰值余额 132,635 排名第 1，贷款状态 repaying」。两题均 retry_count=0。
  * **验收（已达成）**：`tests/test_insight.py` **4 个测试**（柱状图生成、单值/文本不画图、洞察节点写 summary+option、整图以 insight 收尾）；全仓 **66 passed**、ruff 全绿。
  * **Phase 3 完成**：3.1~3.5 全部落地，图已能端到端“问一句 → 检索 → 生成 → 护栏 → 执行 → 结论（含自愈与 HITL）”。
  * 导出 `build_graph(checkpointer, store)` 工厂函数：生产环境注入 Postgres 实例，**单元测试/评测环境支持注入 `MemorySaver` 或关闭 HITL 中断（`eval_mode=True`）**，确保批跑 500 题时不会卡在 `interrupt()` 上！

---

### Phase 4：评测引擎与消融实验（简历核心数据产出）
* **4.1 评测跑批脚本 (`evals/eval_runner.py`)**（已实现）
  * **指标**：EX（结果集一致，浮点 `round(x,4)`、按无序集合比较）、首轮通过率、SRR（重试>0 且最终成功者中恢复的比例）、平均 Token（回调统计 prompt+completion）、平均延迟；每题 pred SQL / 行数 / 错误 / 重试次数都写进 JSON 报告。
  * **评测模式**：`build_graph(eval_mode=True)` 关闭 HITL、护栏不注入 LIMIT、执行放宽到 10,000 行，保证与金标 SQL 可比（生产模式仍是 LIMIT 100 + 100 行）。
  * **实测（30 题，全部 california_schools，deepseek-v4.1-flash，concurrency=3）**：EX **50.0%**，首轮通过 **90.0%**，SRR **100%**（3 题重试全部恢复），平均 7,424 tokens，整批耗时 **339.6s（吞吐 11.3s/题）**，0 执行报错、0 护栏拦截；15 道未命中里 12 道列数一致但取值不同、1 道列数不符、2 道行数不符。
  * **evidence 注入实验（2026-12-10，同批 500 题）**：EX **50.2% → 57.4%（+7.2pp）**，首轮 91.6% → 92.4%，平均 tokens 6,817 → 6,327（-7%），耗时持平；净 +36 题（翻正 75 / 翻负 39，翻正里 64 题带 evidence）。分库涨幅：`toxicology` +18.8pp、`thrombosis_prediction` +18.6pp、`california_schools` +14.3pp、`financial` +13.0pp；`superhero` -6.0pp（约 3 题，疑似噪声）。遗留：52 道“用现成 percent 列”的题 30→30 无改善（需显式禁止直接取百分列）；1 题超时需重试。详见 `evals/reports/g3-evidence-compare-2026-12-10.md`。
  * **G3 全量基线（2026-12-10，500 题）**：EX **50.2%**（251/500），首轮 **91.6%**，SRR **100%**（42 题重试全恢复），6,817 tokens/题，整批 **1,851.6s（3.7s/题）**，0 执行报错 / 0 护栏拦截 / 0 金标执行失败。分库最弱：`superhero` 28.0%、`california_schools` 28.6%、`thrombosis_prediction` 40.7%；最强：`formula_1` 76.4%、`european_football_2` 67.7%。失败 249 题中，行数不同 61 题、行数相同但值/列不同 188 题。与官方 DeepSeek-V4.1-Flash 固定 prompt 基线（SQLite 61.00%）相比 **-10.8pp**，差距来自 harness（单轮 prompt、Selector 仅取首条合法候选、未启用 few-shot），不是模型差异。报告：`evals/reports/g3-full-2026-12-10.{json,md}`。
  * **并发压测（30 题同批，deepseek-v4.1-flash）**：c3 = 339.6s（11.3s/题）→ c8 = 203.5s（6.78s/题）→ c16 = 202.7s（6.76s/题）；10 题样本下 c32（4.86）反倒差于 c16（4.44）。结论：并发 8 即到平台期，瓶颈在本地模型服务生成吞吐。
  * **非确定性提醒**：同批 30 题、temperature=0，三次 EX 为 50.0% / 43.3% / 43.3%，说明输出不完全确定，消融实验需多次取均值。
  * **已知问题**：①延迟口径已改为“只记整批”：30 题 339.6s（11.3s/题）、10 题复跑 74.6s（7.5s/题）；此前“平均 139s”是单题计时含并发排队造成的虚高，该字段已删除；②样本只覆盖 1 个库，EX 不能直接与官方 59.67% 对比；③Selector 目前只是“取第一条合法候选”，未做质量排序。
  * **验收（已达成）**：`tests/test_eval_runner.py` **5 个测试**（浮点容差、行序无关、行数敏感、金标执行、Token 回调）；全仓 **71 passed**、ruff 全绿；报告落在 `evals/reports/eval-30.json`（该目录不进 Git）。
  * **核心逻辑**：
    1. 支持命令行参数 `--config evals/configs/G1_rag.yaml --limit 100 --concurrency 5`（用 `asyncio.Semaphore(5)` 控制并发防 API 限流）。
    2. **EX (Execution Accuracy) 计算规范**：同时在只读 SQLite 上运行 `gold_sql` 与 `pred_sql`；将结果行转为 `set(tuple(...))` 对比（无序场景）或 `list(tuple(...))` 对比（含 `ORDER BY` 场景），并对浮点数做 `round(x, 4)` 容差处理，避免无意义的格式误判。
    3. 记录每题的：`gold_match (bool)`、`first_pass_ok (bool)`、`recovered_by_loop (bool)`、`total_tokens`、`latency_sec`、`error_traceback`。
* **4.2 消融实验推进顺序**（已执行，2026-12-11）
  * **配置开关**：`build_graph(enable_rag / enable_multi / enable_selfheal)`；`eval_runner --config G0..G3 --sample strat --limit 100`（分层抽样按库等比例、seed=0）。
  * **全量结果（2026-12-11，500 题，并发 8）**：G0 **51.8%** → G1 **55.8%**（RAG +4.0pp）→ G2 **56.7%**（两次 56.4/57.0）→ G3 **63.3%**（两次 64.8/61.8；双路+裁判，均值 **+6.6pp**）。tokens：2,925 → 3,193 → 3,752 → 6,705；耗时 2.02 → 2.38 → 3.05 → 4.10 s/题。G3 两次均高于 G2（+8.4 / +4.8pp），方向一致；与官方同模型固定 prompt 基线（SQLite 61.00%）相比，G3 均值 **63.3%（+2.3pp）**。
  * **分层 99 题旧结果（仅留档）**：G0 47.5 / G1 55.6 / G2 62.6 / G3 56.6 / G3+裁判 58.6——与全量结论相反，说明 99 题样本分辨力不足 + 单次方差大；正式结论以全量 500 为准，建议对 G2/G3 各补一次复跑。
  * **结论**：RAG 与自愈各 +7~8pp 为正收益；**双路生成在“Selector 只取第一条合法候选”的前提下是负收益**，当前最优配置是 G2（单路 + RAG + 自愈）。G3 退化分散在多个库，不是单库异常。
  * **限制**：每组仅 1 次，同配置重跑有 ±2~3pp 波动；G2/G3 差 6pp 超噪声，但 +7~8pp 两项仍建议复跑确认。报告：`evals/reports/ablation-2026-12-11.md`。
  * 先跑通 100 题分层抽样集（每轮约 1~2 元）：依次跑 `G0_baseline` $\rightarrow$ `G1_rag` $\rightarrow$ `G2_guard_loop` $\rightarrow$ `G3_full`。
  * 确认每一步都有正向提升且无明显 Bug 后，再跑全量 500 题并将真实指标填入 `docs/DESIGN.md` 第五章表格。

---

### Phase 5：FastAPI 异步服务、观测与 Next.js 前端
* **5.1 FastAPI 后端 (`src/aegis_sql/main.py` & `api/`)**
  * **`lifespan` 管理**：启动时创建 `AsyncConnectionPool`、`AsyncPostgresSaver`、`AsyncPostgresStore`，连接本地 FastMCP Client，并编译全局 `graph` 挂在 `app.state`；关闭时优雅释放连接池。
  * **`POST /chat/stream`**：使用 `EventSourceResponse`（`sse-starlette`）监听 `graph.astream(..., stream_mode=["updates", "messages", "custom"], subgraphs=True, version="v1")`（该组合下每条事件是 `(namespace, mode, chunk)` 三元组，映射为 `{event, namespace, node, data}` 后再推前端），向前端标准化推送 `node_start` / `node_end` / `token` / `hitl_required` / `final_insight` 事件。
  * **`POST /runs/{thread_id}/resume`**：接收前端用户点击确认后的 JSON，调用 `graph.astream(Command(resume=payload), config=...)` 继续推送后续 SSE 流。
  * **`GET /runs/{thread_id}/history`**：调用 `graph.aget_state_history(config)` 返回历史 Checkpoint 列表（包含步数、节点名、生成的 SQL），支持前端点击任意历史节点发起 **Time-Travel（修改状态分叉重跑）**。
* **5.2 Langfuse Cloud 接入**
  * 在 `astream` 的 `config={"callbacks": [langfuse_handler]}` 中传入 `CallbackHandler`，自动记录每个节点的耗时与 Token，**0 本地内存开销**。
* **5.3 Next.js 前端 (`frontend/`)**
  * 保持简洁专业：左侧为会话列表 + Time-Travel 历史节点时间轴；中间为对话与流式进度卡片（折叠展示检索到的表、多路候选 SQL 对比、自愈次数徽章）；遇到 HITL 时对话流内嵌高亮审批/单选卡片；右侧/下方分栏展示 SQL 结果表格与 **ECharts** 动态图表。

---

### Phase 6：测试加固与面试交付包装
* **6.1 自动化测试**
  * `tests/test_graph_flow.py`：使用 `GenericFakeChatModel` 或自定义 Mock LLM 模拟“第 1 次生成错误 SQL $\rightarrow$ 触发自愈节点 $\rightarrow$ 第 2 次修正成功”以及“触发 `interrupt()` $\rightarrow$ `Command(resume=...)` 恢复”的完整状态流转，保证 CI 零 Token 消耗即可验证图逻辑。
  * 全量运行 `uv run ruff check .` 与 `uv run pytest` 确保 0 报错。
* **6.2 简历与 GitHub 包装**
  * 用 `graph.get_graph(xray=True).draw_mermaid_png()` 导出真实编译后的图结构贴入 `README.md`。
  * 录制一段 **2 分钟无声快节奏 Demo GIF/MP4** 放在 README 顶部，重点演示：**1) 模糊词汇弹出 HITL 口径确认卡片 $\rightarrow$ 2) SQL 报错后自动自愈修正 $\rightarrow$ 3) ECharts 出图 $\rightarrow$ 4) 时间旅行回溯改写重跑**。