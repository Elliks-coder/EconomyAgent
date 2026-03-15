# FinDeepResearch — Codex 交接文档

## 一、项目简介

**FinDeepResearch** 是一个企业级金融深度研究 AI Agent。系统接收用户的金融分析查询，通过 LangGraph 多 Agent 状态机（Planner → Retriever → Writer），执行问题拆解、多路检索（Web + Financial API）、结果重排，最终输出带来源引文的深度分析报告。

- 完整架构设计文档见 **[project_plan.md](./project_plan.md)**

---

## 二、当前目录结构

```
EconomyAgent/
├── backend/                    # FastAPI 后端
│   ├── main.py                 # FastAPI 入口
│   ├── requirements.txt        # Python 依赖
│   ├── test_run.py             # 端到端测试脚本
│   ├── venv/                   # Python 虚拟环境（已创建）
│   └── app/
│       ├── api/
│       │   └── routes.py       # POST /research/task + GET /research/stream/{task_id} (SSE)
│       ├── core/
│       │   ├── config.py       # API Keys (Tavily / 阿里云百炼 / Alpha Vantage)
│       │   └── llm.py          # LLM 初始化 (阿里云 DashScope OpenAI 兼容接口)
│       ├── graph/
│       │   ├── state.py        # Pydantic Schemas: SubQuery, RetrievedContext, AgentState
│       │   ├── nodes/
│       │   │   ├── planner.py  # 查询拆解节点
│       │   │   ├── retriever.py# 多路检索节点 (Tavily + yfinance + Alpha Vantage)
│       │   │   └── writer.py   # 报告生成节点 (强制 [Source ID] 引文)
│       │   └── workflow.py     # LangGraph 图: START → planner → retriever → writer → END
│       ├── tools/
│       │   ├── web_search.py   # Tavily Web Search
│       │   └── fin_api.py      # yfinance + Alpha Vantage (fallback)
│       └── utils/
│           └── reranker.py     # Mock 重排器 (待替换为 BGE-Reranker)
├── frontend/                   # Next.js 16 前端
│   ├── package.json            # 依赖: react-markdown, framer-motion, remark-gfm
│   ├── next.config.ts          # API proxy: /api/* → localhost:8000
│   └── src/app/
│       ├── globals.css         # 深色金融终端设计系统 (JetBrains Mono + Outfit)
│       ├── layout.tsx          # Root Layout
│       └── page.tsx            # 主页面: 搜索框 + SSE 流式终端 + Markdown 报告渲染
└── project_plan.md             # 原始架构设计文档
```

---

## 三、已完成的工作 ✅

| Milestone | 状态 | 说明 |
|-----------|------|------|
| **M1: 基础骨架搭建** | ✅ 完成 | FastAPI + Pydantic Schemas + LLM 接口 |
| **M2: LangGraph 状态机** | ✅ 完成 | Planner / Retriever / Writer 节点 + workflow 图 |
| **M3: 多路检索集成** | ✅ 完成 | Tavily Web Search + yfinance + Alpha Vantage (fallback) + Mock Reranker |
| **M4: 报告生成与引文** | ✅ 完成 | Writer Node 强制 `[Source ID: <id>]` 引文格式 |
| **M5: 异步 SSE 接口** | ✅ 完成 | `POST /api/v1/research/task` + `GET /api/v1/research/stream/{task_id}` |
| **M6: 前端界面** | ✅ 完成 | Next.js + TailwindCSS v4 + Framer Motion，深色终端风格 UI |

---

## 四、已知问题 & 待办事项 🔧

### 已知问题
1. **Retriever 中 `fin_api` 的 ticker 提取逻辑** — 当前使用简单的 `parts[-1]` 来猜测股票代码，对于中文查询（如"宁德时代"）不够智能，应由 Planner 直接输出 ticker symbol。
2. **Reranker 是 Mock 实现** — `utils/reranker.py` 仅做简单按 score 排序，未接入真正的 BGE-Reranker 模型。
3. **Vector RAG 和 GraphRAG 是 Mock** — retriever.py 中 `vector` 和 `graph` 工具类型目前返回假数据。

### 待做的增强（按 project_plan.md 的完整规划）
- [ ] 接入 Vector DB（Chroma / Qdrant）实现历史研报 RAG
- [ ] 接入 Neo4j / NetworkX 实现 GraphRAG（产业链关系）
- [ ] 替换 Mock Reranker 为 BGE-Reranker-Large
- [ ] 添加 Self-Reflection 机制：Evaluator 节点在信息不足时回退到 Planner 重新规划
- [ ] 前端优化：Citation 悬浮提示、报告导出为 PDF、历史查询记录
- [ ] LangSmith 全链路追踪接入
- [ ] 生产部署准备（Docker、环境变量外置、限流）

---

## 五、API Keys 配置

当前硬编码在 `backend/app/core/config.py` 中（也支持 `.env` 文件覆盖）：

| Key | 用途 | 状态 |
|-----|------|------|
| `TAVILY_API_KEY` | Tavily Web Search | ✅ 可用 |
| `ALIYUN_API_KEY` | 阿里云百炼 (Qwen LLM) | ⚠️ 欠费 |
| `ALPHA_VANTAGE_API_KEY` | Alpha Vantage 金融数据 | ✅ 可用 |

---

## 六、如何运行

```bash
# 1. 后端
cd backend
venv\Scripts\activate          # Windows
# source venv/bin/activate     # Linux/Mac
python -m uvicorn main:app --reload --port 8000

# 2. 前端 (另一个终端)
cd frontend
npm run dev
# → http://localhost:3001

# 3. 端到端测试 (仅后端，无需前端)
cd backend
venv\Scripts\activate
python test_run.py
```

---

## 七、关键技术选型

- **Backend**: Python 3.11+ / FastAPI (异步)
- **Agent Orchestration**: LangGraph (StateGraph)
- **LLM**: 阿里云百炼 DashScope (OpenAI 兼容接口, model: `qwen-max`)
- **Web Search**: Tavily Search API
- **Financial Data**: yfinance + Alpha Vantage (fallback)
- **Frontend**: Next.js 16 + TailwindCSS v4 + Framer Motion + React Markdown
- **Streaming**: SSE (Server-Sent Events) via `sse-starlette`
