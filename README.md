# EconomyAgent (FinDeepResearch)

Enterprise-style financial deep research agent:
- FastAPI backend + LangGraph (planner -> multi-route retriever -> grounded writer)
- Multi-route retrieval: Tavily (web) + yfinance/AlphaVantage (fin API) + Qdrant (vector) + Neo4j (graph)
- Ingestion pipeline (Phase 1): A-share announcements (Eastmoney) -> chunk -> embed (DashScope `text-embedding-v3`) -> Qdrant, and PDF tables dual-write to Postgres

## Quickstart

### 1) Start local databases (Docker)
```bash
docker compose up -d
```

### 2) Backend
```bash
cd backend
venv\\Scripts\\activate
python -m uvicorn main:app --reload --port 8000
```

### 3) Frontend
```bash
cd frontend
npm install
npm run dev
```

## Ingestion (A-share Announcements)

Default stock list: `./top50_a_share.json` (edit freely).

```bash
cd backend
venv\\Scripts\\activate

# Example: ingest one day (财务报告 + 重大事项), max 100 notices/day
python -m app.ingest.cli announcements --date 2026-03-14

# Skip PDFs (only ingest notice_content)
python -m app.ingest.cli announcements --date 2026-03-14 --skip-pdf
```

Notes:
- Eastmoney PDF attachments use an anti-bot cookie challenge; the downloader includes a Node-based bypass.
- Docling PDF parsing defaults to OCR off (`do_ocr=False`) for speed/stability; enable OCR later if needed for scanned PDFs.

