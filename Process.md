# Process Log

2026-03-14
- Add Docker Compose services for Qdrant + Neo4j.
- Integrate Qdrant (vector) + Neo4j (graph) into retriever multi-route flow (alongside Tavily + yfinance).
- Add DashScope `text-embedding-v3` embeddings support for Qdrant (with a local deterministic embedding mode for tests).
- Add idempotent demo seed data for both databases.
- Add backend integration tests for vector/graph search and retriever routing.
--------------------------------------------------------------------------------

2026-03-15
- Fix ingestion idempotency: skip by `chunk_kind` (not just `doc_id`), so title-only / text-only runs can be upgraded later to ingest PDF markdown + tables.
- Add Qdrant store helpers: `count_doc_points_by_kind` + `doc_has_chunk_kind`.
- Improve vector retrieval: auto-extract A-share codes from the query and filter by `company_nodes`, and exclude stale `demo_seed` points when `DEMO_SEED=false`.
- Add regression tests for "upgrade" ingestion flows (CNINFO + Eastmoney) and chunk_kind counting.
--------------------------------------------------------------------------------

2026-03-15
- Add A-share announcements ingestion pipeline (Eastmoney) with static stock list, category filters (财务报告/重大事项), and max 100 notices/day.
- Add production Qdrant upsert store with deterministic point IDs + doc_id filter to avoid duplicate embedding costs.
- Add Postgres table store for PDF table dual-write, plus docling PDF wrapper (OCR off by default) + table serialization + heuristic/LLM fallback table description.
- Add dfcfw PDF anti-bot bypass (Node-eval cookie challenge) for Eastmoney attachment downloads.
- Add ingestion CLI: `python -m app.ingest.cli announcements --date YYYY-MM-DD [--skip-pdf]`.
- Improve ingestion debuggability: return `error_samples` (stage/doc_id/stock_code) and raise a clear error when DashScope embeddings run without `ALIYUN_API_KEY`.
- Fix DashScope embeddings provider limit: batch embedding requests into chunks of <= 10 inputs to avoid 400 errors during ingestion.
- Add tests for missing `ALIYUN_API_KEY` and ingestion `error_samples`.
- Add root `top50_a_share.json` and `.gitignore`.
--------------------------------------------------------------------------------

2026-03-15
- Retriever: add a deterministic auto-`vector` fallback so internal Qdrant knowledge is always queried at least once even when the Planner only selects `web`/`fin_api`/`graph`.
- Neo4j tool: `graph_neo4j.search_graph` now supports both DEMO mode and real graph mode (Company/Event + `INVOLVED_IN` timeline) and excludes demo nodes in real mode.
- Add Neo4j backfill pipeline from Qdrant payloads + CLI command: `python -m app.ingest.cli graph-backfill-qdrant --max-docs N [--sources cninfo,eastmoney]`.
- Add tests covering: auto-vector fallback, real-graph search, and CLI dispatch for graph backfill.
- Security/config: sanitize `backend/.env.example` (placeholders only) and ensure it is tracked (unignored) while keeping `backend/.env` ignored.
--------------------------------------------------------------------------------

2026-03-16
- Add Neo4j relation extraction pipeline from Qdrant chunks (LLM-based, evidence-level, idempotent keys) covering: Company/Company, Person->Company, Company->Product, Company->Industry, plus Company->Event `INVOLVED_IN` edges.
- Relation extraction uses Aliyun BaiLian (DashScope OpenAI-compatible) model `qwen3.5-flash` via `REL_EXTRACT_MODEL` (overrideable) and anchors companies from both `top50_tech_a_share.json` + `top50_tech_companies.json`.
- Add ingestion CLI command: `python -m app.ingest.cli graph-extract-relations-qdrant [--sources ...] [--max-points N]`.
- Update `backend/.env.example` to include `REL_EXTRACT_MODEL=qwen3.5-flash`.
--------------------------------------------------------------------------------

2026-03-16
- Fix graph relation extraction CLI crash: ChatPromptTemplate no longer treats JSON braces in the system prompt as template variables (regression test added).
- Speed up Neo4j graph injection from Qdrant: add LLM concurrency (`--workers`), per-doc chunk cap (`--max-chunks-per-doc`, default 2), and LLM timeout/caps to prevent "stuck" runs; support `--verbose` progress logs.
--------------------------------------------------------------------------------

# Directory Structure (Current)
```text
EconomyAgent/
  backend/
    .env.example
    app/
      api/
      core/
      graph/
      ingest/
        cli.py
        chunking/
        entities/
        parsers/
        pipelines/
          neo4j_backfill_from_qdrant.py
          neo4j_relation_extract_from_qdrant.py
        sources/
        stores/
      tools/
      utils/
    tests/
      fixtures/
  docs/
    superpowers/
      plans/
      specs/
  docker-compose.yml
  top50_a_share.json
  top50_tech_a_share.json
  top50_tech_companies.json
  Process.md
  project_plan.md
```
