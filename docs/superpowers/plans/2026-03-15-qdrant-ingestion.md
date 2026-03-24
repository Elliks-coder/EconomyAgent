# Qdrant Ingestion Implementation Plan

> **For agentic workers:** REQUIRED: Use superpowers:subagent-driven-development (if subagents available) or superpowers:executing-plans to implement this plan. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Ingest news + A-share announcements/PDFs into Qdrant with required metadata and chunking, and store extracted PDF tables into Postgres for precise querying.

**Architecture:** Add an ingestion subsystem (`app/ingest/`) with connectors, chunkers, entity extraction, and stores. Use DashScope `text-embedding-v3` for embeddings and deterministic point IDs for idempotent upserts.

**Tech Stack:** FastAPI backend (Python), Qdrant, Postgres, docling, tiktoken, akshare/efinance/baostock, APScheduler.

---

### Task 1: Local Infra + Config

**Files:**
- Modify: `D:/EconomyAgent/EconomyAgent/docker-compose.yml`
- Modify: `D:/EconomyAgent/EconomyAgent/backend/app/core/config.py`
- Create: `D:/EconomyAgent/EconomyAgent/backend/.env.example`
- Modify: `D:/EconomyAgent/EconomyAgent/backend/requirements.txt`
- Modify: `D:/EconomyAgent/EconomyAgent/Process.md`

- [ ] Add Postgres service to docker compose with non-conflicting ports and persistent volume
- [ ] Add Postgres DSN and API-key env vars to config (no hardcoded secrets)
- [ ] Add `.env.example` documenting required env vars
- [ ] Add required python deps to `requirements.txt`
- [ ] Update `Process.md` with a directory tree snapshot when new folders are added
- [ ] Verify: `docker compose up -d` and containers healthy

### Task 2: Chunking Utilities (TDD)

**Files:**
- Create: `D:/EconomyAgent/EconomyAgent/backend/app/ingest/chunking/token_splitter.py`
- Create: `D:/EconomyAgent/EconomyAgent/backend/app/ingest/chunking/news_chunker.py`
- Create: `D:/EconomyAgent/EconomyAgent/backend/app/ingest/chunking/markdown_h2_chunker.py`
- Test: `D:/EconomyAgent/EconomyAgent/backend/tests/test_chunking.py`

- [ ] Write failing tests for 600-token chunks with 100-token overlap
- [ ] Implement token window splitting via tiktoken (`cl100k_base`)
- [ ] Implement news paragraph chunker (no paragraph merging)
- [ ] Implement markdown H2 section splitting + token window split
- [ ] Verify tests pass

### Task 3: Entity Extraction (Dictionary + Regex) (TDD)

**Files:**
- Create: `D:/EconomyAgent/EconomyAgent/backend/app/ingest/entities/company_registry.py`
- Create: `D:/EconomyAgent/EconomyAgent/backend/app/ingest/entities/extract.py`
- Test: `D:/EconomyAgent/EconomyAgent/backend/tests/test_entities.py`

- [ ] Write failing tests for code/name extraction from chunk text
- [ ] Implement regex extraction for 6-digit A-share codes and common ticker patterns
- [ ] Implement optional dictionary lookup (cache file, and optional AKShare build step)
- [ ] Verify tests pass

### Task 4: Qdrant Store (Upsert + Query) (TDD)

**Files:**
- Create: `D:/EconomyAgent/EconomyAgent/backend/app/ingest/stores/qdrant_store.py`
- Modify: `D:/EconomyAgent/EconomyAgent/backend/app/tools/vector_qdrant.py`
- Test: `D:/EconomyAgent/EconomyAgent/backend/tests/test_qdrant_store.py`

- [ ] Write failing tests for deterministic point IDs and payload schema presence
- [ ] Implement collection ensure + embed + upsert
- [ ] Update vector retriever to read new payload fields (`text`, `source_url`, `source_id`, `chunk_index`)
- [ ] Verify tests pass (local embeddings mode)

### Task 5: Postgres Table Store (TDD)

**Files:**
- Create: `D:/EconomyAgent/EconomyAgent/backend/app/ingest/stores/postgres_tables.py`
- Test: `D:/EconomyAgent/EconomyAgent/backend/tests/test_postgres_tables.py`

- [ ] Write failing test that inserts a demo table and reads it back
- [ ] Implement DSN-based connection + `CREATE TABLE IF NOT EXISTS`
- [ ] Implement insert and simple query helpers
- [ ] Verify tests pass against local docker Postgres

### Task 6: PDF Parsing + Table Dual Storage (TDD)

**Files:**
- Create: `D:/EconomyAgent/EconomyAgent/backend/app/ingest/parsers/pdf_docling.py`
- Create: `D:/EconomyAgent/EconomyAgent/backend/app/ingest/parsers/table_describe.py`
- Test: `D:/EconomyAgent/EconomyAgent/backend/tests/test_pdf_table_pipeline.py`

- [ ] Write failing tests for table markdown->json and description generation (heuristic mode)
- [ ] Implement docling conversion to markdown + table extraction
- [ ] Implement table description heuristic + optional LLM fallback
- [ ] Verify tests pass

### Task 7: Eastmoney Announcements Connector + Runner (TDD)

**Files:**
- Create: `D:/EconomyAgent/EconomyAgent/backend/app/ingest/sources/eastmoney_announcements.py`
- Create: `D:/EconomyAgent/EconomyAgent/backend/app/ingest/runner.py`
- Create: `D:/EconomyAgent/EconomyAgent/backend/scripts/ingest.py`
- Test: `D:/EconomyAgent/EconomyAgent/backend/tests/test_eastmoney_parsing.py`

- [ ] Write failing tests for art_code extraction + detail API parsing (no network; use fixtures)
- [ ] Implement listing via AKShare + detail API fetch + PDF download
- [ ] Implement runner: iterate docs -> parse -> chunk -> store
- [ ] Verify end-to-end ingestion for a given date with `--limit`

