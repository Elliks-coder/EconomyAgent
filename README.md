# EconomyAgent

Financial-domain multi-agent deep research system built with FastAPI, LangGraph, Next.js, Qdrant, Neo4j, and Postgres.

## What It Does

EconomyAgent takes an investment or company-research query, decomposes it into specialist sub-tasks, gathers evidence from multiple retrieval routes, and produces a grounded report with intermediate reasoning traces and persisted research artifacts.

Current capabilities include:
- Manager-worker research orchestration with structured task contracts
- Multi-route retrieval across web search, crawler, vector memory, graph memory, and finance APIs
- Worker reflection, retry, and compact result handoff back to the manager
- Report generation with citations and attachment support
- LangSmith tracing and dataset hooks
- Optional Python sandbox execution for modeling and chart generation

## Architecture

High-level flow:

`Frontend (Next.js)` -> `FastAPI API` -> `LangGraph workflow` -> `manager / worker agents` -> `writer` -> `SSE streaming` -> `report + artifacts + memory`

Main components:
- `frontend/`: user interface and streaming report experience
- `backend/app/api/`: HTTP and SSE endpoints
- `backend/app/graph/`: LangGraph workflow and node orchestration
- `backend/app/research/`: manager, worker, writer, artifacts, memory, persistence
- `backend/app/tools/`: retrieval and execution tools
- `backend/app/ingest/`: ingestion pipelines for disclosures and documents

## Tech Stack

- Backend: FastAPI, LangGraph, LangChain, Pydantic
- Frontend: Next.js, React
- Storage: Postgres, Qdrant, Neo4j
- LLM / Embeddings: DashScope-compatible models
- Observability: LangSmith
- Execution: Docker-based Python sandbox

## Quick Start

### 1. Clone and install

```bash
git clone https://github.com/Elliks-coder/EconomyAgent.git
cd EconomyAgent
```

### 2. Start local infrastructure

```bash
docker compose up -d
```

This starts:
- Qdrant on `6335`
- Postgres on `5434`
- Neo4j on `7476` / `7689`

### 3. Configure backend secrets locally

```bash
cd backend
copy .env.example .env
```

Fill in your own API keys in `backend/.env`.

Important:
- `backend/.env` is ignored by git
- Do not commit real API keys or tokens
- If you change model settings, restart the backend process

### 4. Start the backend

```bash
cd backend
.\venv\Scripts\python -m uvicorn main:app --port 8000
```

### 5. Start the frontend

```bash
cd frontend
npm install
npm run dev
```

Open `http://127.0.0.1:3001`.

## Environment Notes

The project uses multiple model settings, not just one:
- `MODEL_NAME`
- `COMPACT_MODEL`
- `REL_EXTRACT_MODEL`

The safe template lives in [`backend/.env.example`](backend/.env.example).

## Repository Safety

Before pushing to GitHub:
- Keep real secrets only in local `.env` files
- Make sure `backend/artifacts/`, local logs, and temporary test output stay untracked
- Review `git status` before every push

This repository is configured to ignore common local-only files, including backend env files, runtime artifacts, and frontend test reports.

## Resume-Friendly Summary

If you want to describe this project in a resume or portfolio, a concise version is:

> Built a financial-domain multi-agent deep research system using FastAPI, LangGraph, Next.js, Qdrant, Neo4j, and Postgres; implemented manager-worker orchestration, multi-route retrieval, structured memory, streaming reports, and observability with LangSmith.
