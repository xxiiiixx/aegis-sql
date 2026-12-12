# 📐 系统设计文档：AegisSQL —— 企业级人机协同 Text-to-Insight 智能体引擎

> **工程基准**：MacBook Air 16GB (Apple Silicon) · `uv` 原生 `src/` 包布局（Python 3.12）· OrbStack 单容器轻量化部署（本地额外内存开销 < 1.5GB，0 GPU 依赖）

---

## 一、 项目概述（是什么）

**AegisSQL**（*Aegis = 神盾/守护*）是一个基于 **LangGraph** 构建的生产级自然语言数据分析与归因智能体系统。系统以权威数据集 **BIRD Mini-Dev** 为评测基准，致力于解决真实企业数据分析场景中的五大核心痛点：
* **字段爆炸**：业务库动辄几十张表、上百个字段，全量塞入 Prompt 会引发上下文膨胀与注意力分散。
* **脏数据干扰**：用户自然语言实体与数据库底层真实存储值不一致（如提问“苹果” vs 库内 `"AAPL"`）。
* **业务口径歧义**：存在未定义的业务黑话（如“高价值客户”、“核心留存”），模型盲目猜测极易算错。
* **高危 SQL 失控**：Agent 可能生成修改数据的写操作，或无 `LIMIT` 的大表全量扫描拖垮数据库。
* **经验无法沉淀**：每次新会话都在重复澄清相同的业务口径，或重复犯相同的 SQL 语法错误。

### 核心能力与技术亮点
1. **三层异构混合 RAG 流水线（Hybrid & Schema-Aware RAG）**：
   * **Schema RAG**：通过 **BM25 + 云端 Embedding + RRF 融合排序** 精准裁剪表列，并沿外键图谱做 1-hop 扩展，防止漏掉 `JOIN` 中间表。
   * **Value Grounding RAG**：离线基于 SQLite **FTS5** 构建全文倒排索引，在线对齐用户实体词与数据库真实枚举值，攻克脏数据难题。
   * **Knowledge & Few-Shot RAG**：基于 **`pgvector`** 检索历史沉淀的业务指标口径文档与高置信度 `Question-SQL` 范例。
2. **多路并行优选（Test-Time Compute）**：借鉴顶会论文 *CHASE-SQL* 思想，利用 LangGraph `Send` API 并行派生不同推理策略的 SQL Worker，经由 Selector 节点投票选优。
3. **确定性安全护栏与自愈闭环**：执行前用 `sqlglot` 解析 AST 拦截高危操作并自动注入 `LIMIT`；只读沙箱执行报错时携带数据库 `Traceback` 自动回流修正（最多 3 次）。
4. **原生人机协同（HITL）与时间旅行**：遇到模糊业务口径或高危 SQL 时，利用 `interrupt()` 挂起状态等待前端人工确认，并依托 PostgreSQL Checkpointer 支持历史状态回溯与分叉重放。

---

## 二、 技术栈选型（MacBook Air 16GB 轻量化最优解）

| 层次 | 核心技术 / 工具 | 选型与轻量化考量 |
| :--- | :--- | :--- |
| **包管理与工程布局** | **`uv`** (0.13.x 默认 `src/` 包布局, Python 3.12) + `ruff` + `pytest` | 根目录单 `.venv` 自动 Editable 挂载 `aegis_sql` 包，告别 `PYTHONPATH` 配置 |
| **Agent 编排核心** | **LangGraph >= 1.0.0** (`StateGraph`, `Subgraphs`, `Send`, `interrupt`/`Command`) | 显式状态机控制循环、动态扇出并发与跨请求断点恢复 |
| **模型与向量底座** | **DeepSeek-V3 / Qwen-Plus** + **云端 Embedding API** (`BAAI/bge-m3`) | 全部走云端推理，本地 **0 GPU / 极低 CPU 消耗** |
| **三层 RAG 引擎** | **BM25 (`rank_bm25`)** + **RRF 融合** + **SQLite FTS5** + **`pgvector`** | 兼顾关键词精确匹配、脏数据列值对齐与业务口径语义召回 |
| **持久化与记忆** | **单容器 `pgvector/pgvector:pg18`** (`AsyncPostgresSaver` + `AsyncPostgresStore`) | 一库两用（限额待实测：先用 1GB 验证建库与索引，通过后再下压至 512MB）：同时承接断点快照与长期向量记忆，省去独立向量库与 Redis |
| **协议与工具解耦** | **MCP (`fastmcp>=2.14.7,<3` 服务端 + `langchain-mcp-adapters>=0.3.2,<0.4` 客户端 + `mcp>=1.24,<2` 锁定)** | 三个包必须同锁在 mcp 1.x：`langchain[mcp]` extra 会拉 `fastmcp>=4` → 强制 `mcp 2.x`，而 adapters 0.3.2 要求 `mcp<2`，运行时 ImportError；故**不使用 extra**，直接分别声明 |
| **安全与静态校验** | **`sqlglot`** (AST 解析) + **SQLite Read-Only URI (`?mode=ro`)** | 毫秒级本地静态校验、强制阻断写操作、沙箱超时中断 |
| **全栈服务与前端** | **FastAPI (Async)** + **SSE (`sse-starlette`)** / **Next.js + ECharts** | 实时推送节点流转状态、Token 流、HITL 审批卡片与可视化图表 |
| **可观测与评测** | **Langfuse Cloud (免费版)** + **BIRD Mini-Dev (500 SQLite 题)** | 0 本地容器开销的全链路 Trace 追踪 + 确定性 Execution Accuracy (EX) 评测 |

---

## 三、 系统架构图（Mermaid）

### 3.1 工程系统总体架构图
展示前后端、LangGraph 引擎（`src/aegis_sql`）、标准 MCP Server、`pgvector` 双用途单容器与云端服务的交互边界。

```mermaid
flowchart TB
    subgraph Client ["前端展示层 (Next.js + Tailwind + ECharts)"]
        UI_Chat["多轮对话与钻取交互区"]
        UI_Graph["LangGraph 实时节点状态树"]
        UI_HITL["HITL 口径澄清 / 审批卡片"]
        UI_Chart["结果表格与 ECharts 图表"]
    end

    subgraph Backend ["异步服务层 (FastAPI - src/aegis_sql)"]
        API_Stream["SSE 流式接口 /chat/stream"]
        API_Resume["HITL 恢复接口 /runs/resume"]
        API_History["时间旅行接口 /runs/history"]
    end

    subgraph Engine ["Agent 编排核心 (LangGraph Runtime)"]
        Graph["主状态图 StateGraph & Subgraphs"]
        Guard["sqlglot AST 静态安全护栏"]
        MCP_Cli["MultiServerMCPClient 客户端"]
    end

    subgraph LocalInfra ["本地轻量基础设施 (OrbStack 单容器 + 本地文件)"]
        PG_Dual[("pgvector/pgvector:pg16 (限额待实测)<br/>1. AsyncPostgresSaver 断点快照<br/>2. AsyncPostgresStore 口径与 Few-Shot RAG")]
        MCP_Srv["Database MCP Server (FastMCP)<br/>暴露 get_schema / sample_rows / query"]
        DB_SQLite[("BIRD Mini-Dev SQLite<br/>?mode=ro 只读沙箱 + FTS5 值索引")]
    end

    subgraph Cloud ["云端推理与可观测 (0 本地算力消耗)"]
        LLM["DeepSeek / Qwen LLM API"]
        Emb["云端 Embedding API"]
        Langfuse["Langfuse Cloud (免费版 Trace)"]
    end

    UI_Chat -->|"HTTP 请求"| API_Stream
    UI_HITL -->|"审批恢复请求"| API_Resume
    API_Stream -->|"SSE 状态流推送"| UI_Graph
    API_Stream -->|"SSE 结果与图表"| UI_Chart
    API_History -->|"读取历史 Checkpoint"| PG_Dual

    API_Stream --> Graph
    API_Resume --> Graph
    Graph -->|"静态 AST 校验"| Guard
    Graph -->|"读写 Checkpoint & RAG Store"| PG_Dual
    Graph --> MCP_Cli
    MCP_Cli -->|"MCP 协议调用"| MCP_Srv
    MCP_Srv -->|"只读查询 & FTS5 检索"| DB_SQLite

    Graph -->|"异步推理"| LLM
    Graph -->|"向量化"| Emb
    Graph -.->|"Callback 异步上报"| Langfuse
```

### 3.2 LangGraph 核心状态机流转图
展示图内部的 Nodes、Subgraph、Conditional Edges、`Send` 并行扇出及 Self-Correction 循环控制。

```mermaid
flowchart TD
    START(["START: 用户提问 + thread_id"]) --> MemRecall["1. 知识与情景 RAG 召回<br/>(从 pgvector 检索业务口径与相似 SQL + 裁剪短消息)"]
    MemRecall --> Sub_Link["2. Schema & Value RAG 子图<br/>(BM25 + Embedding 混合检索 + 外键扩展 + FTS5 值对齐)"]

    Sub_Link --> AmbiguityCheck{"3. 语义歧义检查<br/>是否存在未定义业务词?"}

    AmbiguityCheck -->|"有歧义且 Store 无记录"| HITL_Clarify["HITL 中断: interrupt()<br/>前端弹出口径选项等待确认"]
    HITL_Clarify -->|"Command(resume) 恢复并写入 Store"| FanOut
    AmbiguityCheck -->|"口径明确"| FanOut

    FanOut["4. 多路并行调度 (Send API)"] --> Gen_A["SQL Worker A<br/>(分治拆解子查询 CoT)"]
    FanOut --> Gen_B["SQL Worker B<br/>(执行计划引导 CoT)"]

    Gen_A --> Selector["5. 候选 SQL 优选节点<br/>(语法预校验 + 逻辑一致性评选)"]
    Gen_B --> Selector

    Selector --> Guardrail{"6. sqlglot AST 安全护栏"}
    Guardrail -->|"命中写操作 / 无 LIMIT 全表扫"| HITL_Approve["HITL 中断: interrupt()<br/>等待人工审批或改写"]
    HITL_Approve -->|"拒绝"| END_NODE(["END: 终止并返回拦截原因"])
    HITL_Approve -->|"批准"| ExecuteSQL
    Guardrail -->|"安全校验通过"| ExecuteSQL

    ExecuteSQL["7. MCP 只读沙箱执行 SQL"] --> ExecStatus{"8. 执行结果评估"}

    ExecStatus -->|"报错 / 超时 / 结果异常为空 且重试 < 3"| Reflector["9. 反思修复节点<br/>(注入 Traceback + 表样例数据)"]
    Reflector -->|"重新生成修正 SQL"| Guardrail

    ExecStatus -->|"重试耗尽 >= 3"| Fallback["降级兜底节点<br/>(输出排查建议与当前最佳 SQL)"]
    Fallback --> END_NODE

    ExecStatus -->|"执行成功且数据有效"| InsightGen["10. 归因总结与可视化节点<br/>(提炼业务洞察 + 生成 ECharts JSON)"]
    InsightGen --> SaveMem["11. 沉淀情景记忆<br/>(高置信度 Q-SQL 写入 pgvector Store)"]
    SaveMem --> END_NODE
```

### 3.3 核心交互时序图（Sequence Diagram）
完整展示一次包含 **三层 RAG 召回 $\rightarrow$ HITL 断点挂起与恢复 $\rightarrow$ `Send` 多路并行生成 $\rightarrow$ `sqlglot` 校验与自愈执行** 的端到端异步交互链路。

```mermaid
sequenceDiagram
    autonumber
    actor User as 用户
    participant FE as Next.js 前端
    participant API as FastAPI (SSE)
    participant Graph as LangGraph 引擎
    participant PG as pgvector (Saver & Store)
    participant MCP as FastMCP (SQLite)
    participant LLM as 云端 LLM / Emb

    User->>FE: 输入分析问题 (携带 thread_id)
    FE->>API: POST /chat/stream (建立 SSE 长连接)
    API->>Graph: astream(stream_mode=["updates", "messages", "custom"], subgraphs=True, version="v1")

    Note over Graph,MCP: 阶段 1：记忆召回与 Schema / Value RAG
    Graph->>PG: 读取 Checkpointer 断点 & 检索 Store 历史口径
    PG-->>Graph: 返回已有上下文与业务规则
    Graph->>LLM: 问题向量化 (Cloud Embedding API)
    Graph->>MCP: 调用 get_schema 与 FTS5 值对齐检索
    MCP-->>Graph: 返回裁剪后的 DDL 与库内真实枚举值

    Note over Graph,User: 阶段 2：原生人机协同 (HITL 口径澄清)
    opt 检测到未定义业务口径且 Store 无记录
        Graph->>PG: interrupt() 持久化当前断点快照
        Graph-->>API: 抛出中断事件 (附带候选口径)
        API-->>FE: SSE 推送 hitl_required
        FE-->>User: 弹出业务口径确认卡片
        User->>FE: 选择并确认口径定义
        FE->>API: POST /runs/{thread_id}/resume
        API->>Graph: Command(resume=user_choice)
        Graph->>PG: 从断点恢复并将新口径写入长期 Store
    end

    Note over Graph,LLM: 阶段 3：Test-Time Compute 多路并行生成
    par Send API 动态扇出
        Graph->>LLM: SQL Worker A (分治拆解 CoT)
    and
        Graph->>LLM: SQL Worker B (执行计划 CoT)
    end
    LLM-->>Graph: 返回多路候选 SQL
    Graph->>Graph: Selector 节点综合评选最优 SQL

    Note over Graph,MCP: 阶段 4：静态护栏与执行自愈闭环
    loop 自愈执行循环 (最多 3 次)
        Graph->>Graph: sqlglot AST 校验 & 自动注入 LIMIT
        Graph->>MCP: 执行只读 SQL (?mode=ro)
        alt SQL 报错或结果异常为空
            MCP-->>Graph: 返回 Error Traceback
            Graph->>LLM: 携带 Traceback 与表样例重写修正 SQL
        else 执行成功且数据有效
            MCP-->>Graph: 返回查询结果集
        end
    end

    Note over Graph,User: 阶段 5：归因洞察与情景沉淀
    Graph->>LLM: 流式生成业务洞察总结与 ECharts JSON
    LLM-->>Graph: Token 流式返回
    Graph->>PG: 保存最终 Checkpoint 并沉淀高置信度 Q-SQL 至 Store
    Graph-->>API: 持续推送节点状态、Token 流与图表数据
    API-->>FE: SSE 实时渲染状态树、SQL、表格与图表
    FE-->>User: 展示完整分析结果
```

> **SSE 事件契约**：`subgraphs=True` + `version="v1"` 时每条事件是 `(namespace, mode, chunk)` 三元组，`namespace` 为子图路径元组；服务层统一映射为 `{event, namespace, node, data}` 后再推前端，前端只依赖这个扁平结构。

---

## 四、 工程目录结构（`uv init aegis-sql` 原生 `src/` 包架构）

全 Python 工程通过根目录 `pyproject.toml`（`uv_build`）统一管理。`src/aegis_sql` 自动作为可编辑包挂载在 `.venv` 中，`tests/` 与 `evals/` 均可以直接 `from aegis_sql... import ...`：

```text
aegis-sql/
├── .python-version                   # uv 锁定 Python 3.12
├── .venv/                            # uv 统一管理的虚拟环境
├── pyproject.toml                    # 统一依赖 (uv_build) + pytest + ruff 配置
├── uv.lock                           # 精确版本锁文件
├── docker-compose.yml                # 单容器 pgvector/pgvector:pg18 (限额待实测)
├── .env.example                      # 环境变量模板 (LLM / Embedding / PG / Langfuse)
├── .gitignore
├── README.md                         # 项目展示、Demo 截图与核心实验结论
├── docs/
│   ├── DESIGN.md                     # 本设计文档
│   └── TODO.md                       # 分阶段任务清单与避坑指南
│
├── src/
│   └── aegis_sql/                    # 核心后端包 (FastAPI + LangGraph)
│       ├── __init__.py               # uv init 自动生成
│       ├── main.py                   # FastAPI 入口 & Lifespan 管理 (初始化 PG Pool / Checkpointer)
│       ├── config.py                 # Pydantic Settings 配置加载
│       ├── api/
│       │   ├── chat.py               # /chat/stream (SSE 多模式流式推送)
│       │   ├── runs.py               # /runs/{thread_id}/resume & /history (时间旅行)
│       │   └── schemas.py            # API 请求与响应体定义
│       ├── graph/                    # 【核心】LangGraph 状态机
│       │   ├── state.py              # 主图 AgentState 与子图 SchemaState (含 Reducer)
│       │   ├── builder.py            # 编译 StateGraph (绑定 AsyncPostgresSaver & Store)
│       │   ├── edges.py              # 条件路由 (歧义判断、Send 分发、自愈循环控制)
│       │   ├── subgraphs/
│       │   │   └── schema_linking.py # Schema 混合检索与 FTS5 值对齐子图
│       │   └── nodes/
│       │       ├── memory.py         # pgvector Store 业务口径/Few-shot 召回与沉淀节点
│       │       ├── generators.py     # 多策略 SQL Worker 与 Selector 优选节点
│       │       ├── guard_exec.py     # sqlglot 护栏校验与 MCP 执行节点
│       │       ├── reflection.py     # Error Traceback 归因与自愈节点
│       │       └── insight.py        # 数据洞察总结与 ECharts 配置生成节点
│       ├── mcp_server/               # 解耦的 MCP 工具服务端
│       │   └── sqlite_server.py      # 基于 FastMCP 暴露 get_schema / sample_rows / query
│       ├── rag/                      # 三层 RAG 索引与检索核心模块
│       │   ├── indexer.py            # 离线构建表结构 BM25/向量索引与 SQLite FTS5 值索引
│       │   └── retriever.py          # 混合检索器 (BM25 + Embedding + RRF 融合 + 外键扩展)
│       └── guardrails/
│           └── ast_checker.py        # 基于 sqlglot 的 AST 校验、表列检查与 LIMIT 注入
│
├── tests/                            # 自动化测试 (uv run pytest)
│   ├── test_ast_checker.py           # sqlglot 安全护栏单元测试
│   └── test_graph_flow.py            # Mock LLM 的图状态流转与断点恢复集成测试
│
├── evals/                            # 【面试核心亮点】低成本自动化评测与消融实验
│   ├── download_bird.py              # BIRD Mini-Dev 数据集自动下载与解压校验
│   ├── eval_runner.py                # 异步批量评测引擎 (计算 EX, SRR, Tokens, Latency)
│   ├── configs/                      # 消融实验开关配置 (G0_baseline.yaml ~ G3_full.yaml)
│   └── reports/                      # 存放实验明细 JSON 与统计报告 (不进 Git)
│
├── data/                             # BIRD SQLite 数据库文件 (体积待实测, 不进 Git)
│   └── bird_mini_dev/
│
└── frontend/                         # Next.js (React) 可视化工作台 (独立 package.json)
    ├── package.json
    └── src/
        ├── app/page.tsx              # 主工作台布局
        └── components/
            ├── StreamTimeline.tsx    # 实时展示 LangGraph 节点流转进度
            ├── HitlModal.tsx         # 业务口径澄清 / 高危 SQL 审批弹窗
            ├── TimeTravelPanel.tsx   # Checkpoint 历史快照回溯与分叉重试控件
            └── InsightChart.tsx      # ECharts 图表与 SQL 结果表格渲染组件
```

---

## 五、 评测方案与实验结果框架（待实验补充）

> **低成本迭代策略**：开发调试阶段使用 `--limit 100`（按 11 个 SQLite 库分层抽样 100 题，单轮 API 成本约 1~2 元人民币）；系统定型后跑全量 500 题产出最终简历数据。

### 5.1 实验配置与核心指标定义
* **评测基准**：BIRD Mini-Dev (`mini_dev_sqlite.json`，500 题，含 Simple / Moderate / Challenging 难度标签)。
* **推理模型**：`[待填入，如 deepseek-chat]`，`temperature = 0.0`。
* **核心指标**：
  1. **EX (Execution Accuracy, 执行准确率)**：生成 SQL 与 Gold SQL 在目标 SQLite 库上的执行结果集完全一致的比例（硬核确定性指标，无需 LLM 裁判）。
  2. **SRR (Self-Correction Recovery Rate, 自愈恢复率)**：初次 SQL 执行报错或返回空集，经 LangGraph 反思自愈环最终修复成功的比例（直接验证 Graph 循环架构收益）。
  3. **Avg Tokens / Query**：单题平均总 Token 消耗（验证 Schema RAG 裁剪与记忆复用的成本收益）。
  4. **Avg Latency (s)**：单题端到端平均响应耗时。

### 5.2 表 1：消融实验对比（Ablation Study）
*用于量化证明三层 RAG、安全自愈环与多路并行等工程模块对准确率和成本的实际贡献。*

| 实验组配置 | EX 准确率 (%) | 初次执行通过率 (%) | 自愈恢复率 SRR (%) | 单题平均 Token | 平均耗时 (s) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **G0: Baseline** (单次全量 DDL Prompt，无图编排) | 51.8% | 98.2% | N/A | 2,925 | 2.02s |
| **G1: + Schema & Value RAG** (混合检索 + FTS5 值对齐) | 55.8% | 98.6% | N/A | 3,193 | 2.38s |
| **G2: + Guardrail & Loop** (`sqlglot` + 最多 3 次自愈) | 56.7%<br/>(56.4 / 57.0) | 93.2% | 100% | 3,752 | 3.05s |
| **G3: Full AegisSQL** (+ `Send` 多路 + 裁判 Selector) | **63.3%**<br/>(64.8 / 61.8) | 94.4% | 100% | 6,705 | 4.10s |

> **数据来源**：2026-12-11，`deepseek-v4.1-flash`，**全量 500 题**；G0/G1 各 1 次、G2/G3 各 2 次（括号内为两次结果），并发 8。G3 均值 **63.3%**，比官方同模型固定 prompt 基线（SQLite 61.00%）高 **2.3pp**；两次运行中 G3 均高于 G2（+8.4 / +4.8pp），方向一致，单次方差约 ±1.5~3pp。

### 5.3 表 2：分难度维度准确率拆解（Difficulty Breakdown）

| 方案版本 | Simple (简单) | Moderate (中等) | Challenging (困难) | Overall EX (%) |
| :--- | :---: | :---: | :---: | :---: |
| **G0: Baseline** | `待测` | `待测` | `待测` | `待测` |
| **G3: Full AegisSQL** | `待测` | `待测` | `待测` | `待测` |

### 5.4 表 3：典型失败案例归因框架（Error Analysis）
*每轮实验后抽样 20~30 条 Bad Case 进行人工归因，形成工程闭环迭代记录：*

| 错误类别 | 占比 (%) | 典型 Bad Case 现象 | 迭代优化对策 |
| :--- | :---: | :--- | :--- |
| **1. Schema RAG 漏召回** | `待统计` | 关键 Join 中间表或外键未进入 Top-K | `[例如：强化外键图谱 1-hop 邻接扩展逻辑]` |
| **2. 脏数据值未对齐** | `待统计` | 字符串大小写、缩写或日期格式与库内实际值不符 | `[例如：优化 FTS5 模糊分词与采样展示行数]` |
| **3. 业务口径 / Evidence 缺失** | `待统计` | 未召回外部公式定义导致聚合逻辑错误 | `[例如：优化 pgvector 召回阈值与 HITL 触发时机]` |
| **4. 复杂 SQL 逻辑幻觉** | `待统计` | 窗口函数、`GROUP BY` 层级或 `NULL` 除零处理不当 | `[例如：在 Reflection Prompt 中注入 SQLite 方言常见陷阱清单]` |

---
