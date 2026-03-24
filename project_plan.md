


**《FinDeepResearch：企业级金融深度研究 Agent 架构与开发指南》**。

---

```markdown
# 📈 FinDeepResearch: Enterprise-Grade Financial Deep Research Agent

## 1. 项目概述 (Project Overview)
本项目旨在开发一个面向金融垂直领域的深度异步研究智能体。系统接收复杂的金融分析查询，通过多 Agent 协同（基于 LangGraph 状态机），自动化执行问题拆解、多路检索（Web + Vector RAG + GraphRAG + 结构化 API）、交叉重排验证，最终输出带详尽来源溯源（Citations）的深度分析报告。

**核心设计原则 (Core Principles for AI Assistant):**
- **Type Safety**: 全局使用 Pydantic V2 进行结构化输入/输出验证。
- **Resilience**: 所有外部 API 调用（LLM, Search, DB）必须包含 Retry 机制和 Timeout 兜底逻辑。
- **Traceability**: 支持使用 LangSmith 追踪全链路状态。
- **Modularity**: 遵循高内聚低耦合原则，各 Agent 节点独立可测。

---

## 2. 技术栈选型 (Tech Stack)
- **Backend Framework**: Python 3.11+ / FastAPI (异步优先)
- **Agent Orchestration**: LangGraph / LangChain Core
- **LLM Engine**: 统一抽象接口，支持 OpenAI (GPT-4o) / Anthropic (Claude 3.5 Sonnet) / DeepSeek API
- **Retrieval Engine**:
  - Web Search: Tavily Search API
  - Vector DB: Qdrant / Milvus (本地可先用 Chroma)
  - GraphRAG: Neo4j / NetworkX
  - Financial API: `yfinance` (实时股票/财报数据)
- **Reranker**: BGE-Reranker-Large (基于 HuggingFace / Xinference)
- **Frontend (Phase 2)**: Next.js + TailwindCSS + SSE (Server-Sent Events 实时流式输出)

---

## 3. LangGraph 状态机架构图 (StateGraph Architecture)

系统基于有向循环图构建，核心 `AgentState` 必须贯穿始终：

```text
[User Input] 
    │
    ▼
(1. Planner Node) ──▶ 拆解子问题，生成多维度检索计划 (Sub-queries)
    │
    ▼
(2. Parallel Retrieval Nodes) 
    ├──▶ Web Search Agent
    ├──▶ Vector RAG Agent (历史研报/长文本)
    ├──▶ GraphRAG Agent (产业链关系/实体映射)
    └──▶ FinAPI Agent (实时财务指标)
    │
    ▼
(3. Reranker & Evaluator Node) ──▶ 多路召回结果融合 (RRF)，BGE 重排，过滤噪音
    │                             (如果信息不足，触发 Self-Reflection 返回 Planner)
    ▼
(4. Report Writer Node) ──▶ 生成最终研报，强制标注来源 [Citation]
```

---

## 4. 核心数据结构定义 (Core Data Schemas - Pydantic)

在编写代码时，请严格遵守以下核心数据结构：

```python
from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional

class SubQuery(BaseModel):
    query: str = Field(..., description="拆解后的具体子查询")
    tool_name: str = Field(..., description="推荐使用的工具(web/vector/graph/fin_api)")

class RetrievedContext(BaseModel):
    content: str = Field(..., description="召回的文本片段")
    source: str = Field(..., description="信息来源标识(URL或文档ID)")
    score: float = Field(..., description="重排后的相关性得分")

class AgentState(TypedDict):
    original_query: str
    sub_queries: List[SubQuery]
    gathered_contexts: List[RetrievedContext]
    report_draft: Optional[str]
    current_iteration: int
    messages: Annotated[list[AnyMessage], add_messages]
```

---

## 5. 后端 API 接口规范 (API Spec)

### 5.1 提交研究任务
- **Endpoint**: `POST /api/v1/research/task`
- **Request**: `{ "query": "分析宁德时代2025H1财报及固态电池布局", "depth": "deep" }`
- **Response**: `{ "task_id": "uuid-1234-5678", "status": "processing" }`

### 5.2 SSE 实时状态流订阅 (用于前端进度展示)
- **Endpoint**: `GET /api/v1/research/stream/{task_id}`
- **Protocol**: Server-Sent Events (SSE)
- **Yields**: 
  - `{"event": "thought", "data": "正在拆解分析问题..."}`
  - `{"event": "tool", "data": "调用 GraphRAG 搜索 '固态电池供应链'"}`
  - `{"event": "result", "data": "# 深度研究报告\n..."}`

---

## 6. 目录结构规划 (Directory Structure)

```text
findeepresearch/
├── backend/
│   ├── app/
│   │   ├── api/            # FastAPI 路由层 (routes)
│   │   ├── core/           # 配置 (config.py, LLM 初始化)
│   │   ├── graph/          # LangGraph 核心逻辑
│   │   │   ├── state.py    # 状态定义 (AgentState)
│   │   │   ├── nodes/      # 拆分的各节点逻辑 (planner.py, retriever.py, writer.py)
│   │   │   └── workflow.py # 图的组装与编译
│   │   ├── tools/          # 具体工具实现 (web_search, graph_rag, fin_api)
│   │   └── utils/          # 辅助函数 (reranker, text_chunker)
│   ├── main.py             # FastAPI 入口
│   └── requirements.txt
├── frontend/               # Next.js 前端代码
└── project_plan.md         # 本架构文档
```

---

## 7. 给 AI 助手的 Vibe Coding 开发步骤指导 (Milestones for AI)

当人类开发者向你发送 "开始 Milestone X" 时，请严格按照以下步骤生成代码：

- **Milestone 1: 基础骨架搭建** 
  - 任务：初始化 FastAPI 环境，建立目录结构，定义 Pydantic Schemas (`state.py`)，打通基础的 OpenAI/Anthropic 接口调用。
- **Milestone 2: LangGraph 状态机连通**
  - 任务：编写 `planner.py` 和 Mock 版本的 Retriever 节点，组装 `workflow.py`，确保图的流转正常并能输出基本结果。
- **Milestone 3: 多路检索器集成**
  - 任务：在 `tools/` 目录下真实实现 Tavily Web Search 和 `yfinance` 股票查询。引入 `BGE-Reranker` （可先用本地轻量模型 mock）。
- **Milestone 4: 报告生成与引文机制 (Grounding)**
  - 任务：在 `writer.py` 中编写复杂的 Prompt，要求模型必须利用 `gathered_contexts`，并且在生成文本时严格使用 `[source_id]` 的格式添加引文。
- **Milestone 5: 异步与 SSE 接口**
  - 任务：完善 API 层，使用 `asyncio` 和 FastAPI 的 `StreamingResponse`，将 LangGraph 的内部状态流转化为前端可用的 SSE 事件流。