# CNINFO Coldstart Ingestion Implementation Plan

> **For agentic workers:** REQUIRED: Use superpowers:executing-plans to implement this plan. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a CNINFO (巨潮资讯) official disclosure ingestion pipeline to coldstart Qdrant with high-quality A-share PDFs for a curated tech top50 list, with BYD (002594) deeper backfill for demo.

**Architecture:** Fetch disclosure list from CNINFO `hisAnnouncement/query` (fulltext), download PDFs from `static.cninfo.com.cn`, parse via docling to markdown + tables, chunk (H2 + 600/100 token windows), upsert chunks into Qdrant with rich metadata, and dual-write extracted tables into Postgres for exact query.

**Tech Stack:** requests/httpx, docling, tiktoken, qdrant-client, psycopg, pytest

---

## File Structure

**Create**
- `backend/app/ingest/sources/cninfo_disclosure.py`  
  CNINFO list API client + PDF URL helpers + dataclasses.
- `backend/app/ingest/pipelines/cninfo_disclosure_ingest.py`  
  Coldstart selection + ingestion orchestration for a list of stock codes (per-company + global caps, BYD special cap).
- `top50_tech_a_share.json`  
  Curated A-share tech top50 starter list (editable).

**Modify**
- `backend/app/ingest/cli.py`  
  Add `cninfo` subcommand.
- `README.md`  
  Document CNINFO ingestion usage.
- `Process.md`  
  Log change + update directory structure tree.

**Tests**
- `backend/tests/test_cninfo_source.py`
- `backend/tests/test_cninfo_pipeline_selection.py`
- `backend/tests/test_cninfo_ingest_pipeline_smoke.py`

---

## Chunk 1: CNINFO Source Client

### Task 1: Add CNINFO source types + list fetcher

**Files:**
- Create: `backend/app/ingest/sources/cninfo_disclosure.py`
- Test: `backend/tests/test_cninfo_source.py`

- [ ] **Step 1: Write failing tests for request payload + parsing**
```python
def test_cninfo_builds_stock_param_with_orgid():
    # expects stock="002594,gshk...."
    ...
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest -q backend/tests/test_cninfo_source.py -k stock_param`  
Expected: FAIL (module missing)

- [ ] **Step 3: Implement minimal CNINFO client**
  - Fetch orgId from `http://www.cninfo.com.cn/new/data/szse_stock.json`
  - POST `http://www.cninfo.com.cn/new/hisAnnouncement/query`
  - Parse `announcementId/announcementTitle/announcementTime/adjunctUrl/orgId/secCode/secName`

- [ ] **Step 4: Run tests to verify pass**

Run: `pytest -q backend/tests/test_cninfo_source.py`  
Expected: PASS

- [ ] **Step 5: Commit**
```bash
git add backend/app/ingest/sources/cninfo_disclosure.py backend/tests/test_cninfo_source.py
git commit -m "feat: add cninfo disclosure source client"
```

---

## Chunk 2: Selection Logic (Caps + Keywords)

### Task 2: Implement ranking + selection with per-company/global caps

**Files:**
- Create: `backend/app/ingest/pipelines/cninfo_disclosure_ingest.py`
- Test: `backend/tests/test_cninfo_pipeline_selection.py`

- [ ] **Step 1: Write failing tests for selection caps**
```python
def test_selection_respects_per_company_and_global_caps_and_byd_special():
    ...
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest -q backend/tests/test_cninfo_pipeline_selection.py`  
Expected: FAIL

- [ ] **Step 3: Implement selection**
  - Per-company limit default 20
  - Global cap default 800
  - Special cap: 002594 -> 200 (always included first)
  - Title keyword weighting (strategic keywords) + recency sort

- [ ] **Step 4: Run tests to verify pass**

Run: `pytest -q backend/tests/test_cninfo_pipeline_selection.py`  
Expected: PASS

- [ ] **Step 5: Commit**
```bash
git add backend/app/ingest/pipelines/cninfo_disclosure_ingest.py backend/tests/test_cninfo_pipeline_selection.py
git commit -m "feat: add cninfo coldstart selection with caps"
```

---

## Chunk 3: Ingestion Orchestration (PDF -> docling -> Qdrant/Postgres)

### Task 3: Implement ingestion pipeline smoke (monkeypatched)

**Files:**
- Modify: `backend/app/ingest/pipelines/cninfo_disclosure_ingest.py`
- Test: `backend/tests/test_cninfo_ingest_pipeline_smoke.py`

- [ ] **Step 1: Write failing test for “download->parse->upsert” flow**
```python
def test_cninfo_ingest_pipeline_upserts_pdf_markdown_chunks(monkeypatch):
    ...
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest -q backend/tests/test_cninfo_ingest_pipeline_smoke.py`  
Expected: FAIL

- [ ] **Step 3: Implement ingestion**
  - Deterministic `doc_id` prefix `cninfo:<announcement_id>`
  - Download PDF to `backend/data/pdfs_cninfo/`
  - Parse via existing `convert_pdf_to_markdown_and_tables`
  - Chunk via `chunk_markdown_h2` (600/100)
  - Upsert to Qdrant with `company_nodes=[stock_code] + extracted_codes`
  - Tables: insert into Postgres + embed `table_desc` into Qdrant
  - Stats include `error_samples` like other pipeline

- [ ] **Step 4: Run tests to verify pass**

Run: `pytest -q backend/tests/test_cninfo_ingest_pipeline_smoke.py`  
Expected: PASS

- [ ] **Step 5: Commit**
```bash
git add backend/app/ingest/pipelines/cninfo_disclosure_ingest.py backend/tests/test_cninfo_ingest_pipeline_smoke.py
git commit -m "feat: add cninfo pdf ingestion into qdrant + postgres"
```

---

## Chunk 4: CLI + Coldstart List + Docs

### Task 4: Add tech top50 list + CLI command

**Files:**
- Create: `top50_tech_a_share.json`
- Modify: `backend/app/ingest/cli.py`
- Modify: `README.md`
- Modify: `Process.md`

- [ ] **Step 1: Write failing CLI test for new subcommand**
  - Extend `backend/tests/test_ingest_cli.py` with `cninfo` dispatch test (monkeypatch pipeline function)

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest -q backend/tests/test_ingest_cli.py`  
Expected: FAIL

- [ ] **Step 3: Implement CLI**
  - `python -m app.ingest.cli cninfo --start-date 2025-01-01 --end-date 2026-03-15`
  - Defaults:
    - stocks-file: repo root `top50_tech_a_share.json`
    - per-company: 20
    - global-max: 800
    - byd-limit: 200
    - market: 沪深京
  - Optional: `--skip-pdf` for quick dry runs

- [ ] **Step 4: Add curated `top50_tech_a_share.json`**
  - Include 002594 BYD and other tech/EV/semiconductor/internet names (editable).

- [ ] **Step 5: Update docs**
  - `README.md` usage examples
  - `Process.md` log and directory tree update

- [ ] **Step 6: Run full test suite**

Run: `pytest -q` (in `backend/`)  
Expected: PASS

- [ ] **Step 7: Commit**
```bash
git add top50_tech_a_share.json backend/app/ingest/cli.py backend/tests/test_ingest_cli.py README.md Process.md
git commit -m "feat: add cninfo coldstart cli and tech top50 list"
```

