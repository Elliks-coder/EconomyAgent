# Setup

This repo is usually worked from:

`D:\EconomyAgent\EconomyAgent`

## 1. Start local services

From the repo root:

```bash
docker compose up -d
```

This starts:
- Qdrant on `http://localhost:6335`
- Neo4j on `bolt://localhost:7689`
- Postgres on `localhost:5434`

## 2. Start the backend

```bash
cd D:\EconomyAgent\EconomyAgent\backend
copy .env.example .env
.\venv\Scripts\activate
python -m uvicorn main:app --reload --port 8000
改模型要同时改config.py：
MODEL_NAME: str = "qwen3-vl-235b-a22b-thinking" # Assuming Aliyun DashScope (qwen-max) is used given the key
    COMPACT_MODEL: str = "qwen3.5-35b-a3b"
    # Relation extraction model (Graph injection)
    REL_EXTRACT_MODEL: str = "qwen3.5-flash"
```

Backend API base:

`http://localhost:8000`

## 3. Start the frontend

```bash
cd D:\EconomyAgent\EconomyAgent\frontend
npm install
npm run dev
```

Frontend runs on:

`http://localhost:3001`

## 4. Send a query to the agent

Use the research task endpoint:

```bash
curl -X POST http://localhost:8000/api/v1/research/task ^
  -H "Content-Type: application/json" ^
  -d "{\"query\":\"请分析比亚迪2025年的战略布局\"}"
```

Optional:
- `task_id`: reuse an existing task and resume its history
- `depth`: currently accepted by the API, internal behavior is manager-worker

## 5. Read progress and results

- `GET /api/v1/research/stream/{task_id}` for SSE progress
- `GET /api/v1/research/task/{task_id}` for full task detail
- `GET /api/v1/research/tasks` for the history sidebar

## 6. Where outputs are stored

- Postgres: task/session/message/event/worker_run/memory tables
- Markdown artifacts: `backend/artifacts/research/{task_id}/`
- Worker worklogs: `worker_worklog_md`
- Final report: `final_report_md`

## 7. Memory chain

At task end the backend now sinks:
- worker worklogs into episodic memory (Qdrant)
- stable facts and report summaries into semantic memory (Neo4j)

This keeps the research history traceable and lets later tasks recall earlier findings.
