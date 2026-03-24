# Qdrant Ingestion (News + Announcements + PDF) Design

**Date:** 2026-03-15

## Goal
Build a production-oriented ingestion pipeline that continuously collects financial domain documents (news + A-share announcements/PDF reports), chunks them with deterministic rules, extracts entity metadata, embeds with DashScope `text-embedding-v3`, and upserts into Qdrant. If PDFs contain tables, store tables in **two paths**: (1) table-to-text description in Qdrant for semantic search, (2) structured tables in Postgres for precise queries.

## Non-Goals (Phase 1)
- No full “GraphRAG” knowledge graph construction.
- No complex SQL query planner for tables in the agent workflow (we only guarantee tables are stored and retrievable by key fields).
- No comprehensive company/industry ontology; only a pragmatic “dictionary + regex” extractor.

---

## Architecture
We implement a self-owned ingestion subsystem under `backend/app/ingest/` with clear responsibilities:

- **Connectors**: fetch document metadata + raw content (API first, crawler fallback).
- **Parsers**: PDF -> docling -> Markdown; table extraction.
- **Chunkers**: paragraph-based (news) and H2-based (PDF markdown), with token-window splitting (600 tokens, overlap 100).
- **Entity Extractor**: company codes/names/aliases/industries from chunk text (dictionary + regex).
- **Stores**:
  - Qdrant: upsert all chunks with the full metadata payload.
  - Postgres: store table markdown + structured JSON for exact lookup.
- **Runner**: CLI + optional scheduler (APScheduler).

---

## Data Model

### 1) Document (normalized)
Minimum fields:
- `doc_type`: `"research_report" | "news" | "earnings_transcript" | "annual_report" | "table"`
- `source_url`: canonical URL (PDF URL or news URL)
- `publish_date`: ISO date `YYYY-MM-DD` when available
- `title`: optional
- `company_seed`: optional `{ codes: [...], names: [...] }` from the source (e.g., announcement row)
- `raw_text`: for plain-text sources
- `pdf_bytes`: for PDF sources

### 2) Chunk (stored in Qdrant)
Each chunk payload follows the required schema:
- **Content identity**
  - `text: str`
  - `source_id: str` (global unique, format: `{doc_type}_{hash[:8]}`)
  - `chunk_index: int`
  - `total_chunks: int`
- **Source info**
  - `doc_type: Literal[...]`
  - `source_url: str`
  - `publish_date: str` (ISO)
- **Entity linking (core)**
  - `company_codes: List[str]` (e.g., `["300750", "002594"]`)
  - `company_names: List[str]` (standardized)
  - `mentioned_aliases: List[str]` (original mentions)
  - `industries: List[str]`
- **Retrieval helper**
  - `chunk_type: "text" | "table" | "title_summary"`
  - `parent_doc_id: str` (same doc shares this, tables reference the PDF parent)
  - `is_key_chunk: bool`

**Idempotency requirement**
- Point ID is a deterministic UUID (uuid5) derived from:
  - `source_id + chunk_type + chunk_index`
- Re-ingestion is safe and results in upserts (no duplicates).

### 3) Table Record (stored in Postgres)
Fields (minimal viable):
- `table_id UUID PRIMARY KEY`
- `parent_doc_id TEXT NOT NULL`
- `source_url TEXT NOT NULL`
- `publish_date DATE NULL`
- `company_codes TEXT[]`
- `company_names TEXT[]`
- `table_markdown TEXT NOT NULL`
- `table_json JSONB NOT NULL` (rows/cols data)
- `created_at TIMESTAMPTZ NOT NULL DEFAULT now()`

---

## Chunking Rules

### News (short text)
- Split by **paragraphs** (blank lines / `\n\n`).
- Each paragraph is a chunk if <= 600 tokens.
- If a paragraph exceeds 600 tokens:
  - Token-window split within the paragraph only:
    - window size 600 tokens
    - overlap 100 tokens

### PDF (docling -> markdown)
- Convert to Markdown via docling.
- Split by **H2 sections** (`## `).
- If a section exceeds 600 tokens:
  - Token-window split (600/100).
- Create an additional `title_summary` chunk:
  - a compact TOC or list of H2 titles
  - `chunk_type="title_summary"`, `is_key_chunk=true`

### Tokenization
- Use `tiktoken` with a stable encoding (default: `cl100k_base`) as the token counter/splitter.
- This is an approximation for Qwen tokenization but provides deterministic chunk sizes and protects against prompt/token overflow.

---

## Table Dual Storage
For each table detected by docling (`document.tables`):
1. **Qdrant path**: store a table “semantic description” chunk:
   - `doc_type="table"`, `chunk_type="table"`, `parent_doc_id=<pdf source_id>`
   - Description generation strategy:
     - Try to serialize to natural language using dataframe headers + a small sample.
     - If table is large/complex or parsing fails: fallback to LLM summary (Chat via DashScope). If LLM fails, fallback to heuristic description.
2. **Postgres path**: store `table_markdown` + `table_json`:
   - `table_json` should preserve rows/columns for exact queries.

---

## Sources (Phase 1)

### Announcements / PDF (A-share)
Primary connector: **Eastmoney announcements via AKShare**
- List page: `ak.stock_notice_report(symbol, date=YYYYMMDD)` returns rows with detail URL.
- Detail API: `https://np-cnotice-stock.eastmoney.com/api/content/ann?art_code=AN...`
  - provides `notice_title`, `notice_date`, `notice_content`
  - provides `attach_url_web` for PDF when available
- For PDF attachments:
  - Download PDF bytes from `attach_url_web`
  - Parse via docling

Fallback: efinance, then crawler (future).

### News
- Finnhub (API key required): general or company news endpoints
- Alpha Vantage `NEWS_SENTIMENT` (API key required)
- If rate-limited/unavailable: crawler (future)

---

## Configuration (.env)
All keys MUST be read from environment; never hardcode secrets in code.
- `ALIYUN_API_KEY` (DashScope)
- `DASHSCOPE_BASE_URL` (default: compatible-mode URL)
- `EMBEDDINGS_MODEL=text-embedding-v3`
- `FINNHUB_API_KEY`
- `ALPHA_VANTAGE_API_KEY`
- `QDRANT_URL` + `QDRANT_COLLECTION`
- `POSTGRES_DSN` (or host/user/password/db)
- `DEMO_SEED` (off by default in production)

---

## Error Handling & Resilience
- Each connector should be independently retryable.
- A single document parse failure must not stop the whole run:
  - log error
  - mark document failed
  - continue
- Qdrant and Postgres failures should fail fast in “strict mode” but be optionally soft-fail in “best-effort mode”.

---

## Testing Strategy
- Unit tests:
  - paragraph chunker respects 600/100 token window
  - markdown H2 splitter
  - deterministic IDs
  - entity extraction on known examples
- Integration tests (local docker):
  - Qdrant upsert + query works (use local deterministic embeddings mode)
  - Postgres table insert works

---

## Ops: Process.md Directory Tree Requirement
Whenever directory structure changes, update `Process.md` to include a “current directory structure tree” (similar to `project_plan.md`).
This tree should reflect the latest location/purpose of new ingestion modules and docs.

