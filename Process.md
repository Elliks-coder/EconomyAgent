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

2026-03-16
- Add Qdrant hybrid storage: each Point stores both `dense` (DashScope `text-embedding-v3`) and `bm25` (FastEmbed sparse) vectors in the same collection.
- Add BM25 keyword recall: Qdrant retrieval now emits two ranked lists (`qdrant:dense:*` and `qdrant:bm25:*`) without early fusion (global fusion happens later).
- Add global RRF fusion in `reranker.py` to fuse results across Qdrant/graph/web/fin_api (dedup by canonical key, prefer qdrant dense as representative).
- Retriever now prefixes sources for grouping: `web:*`, `fin_api:*`, `graph:*` (vector remains `qdrant:*`).
- Add migration CLI to backfill BM25 into a new hybrid collection without re-embedding dense vectors:
  - `python -m app.ingest.cli qdrant-backfill-bm25 --src fin_deep_research --dst fin_deep_research_hybrid`
- Update `backend/.env.example` default `QDRANT_COLLECTION` to `fin_deep_research_hybrid`.
- Add tests: BM25 helper, RRF reranker, CLI dispatch updates.
--------------------------------------------------------------------------------

2026-03-17
- Add deep-research ranking pipeline after multi-route recall:
  - RRF global fusion (coarse) -> optional Cross-Encoder rerank (`BAAI/bge-reranker-base`) -> time decay -> final Top5 contexts for the writer prompt.
- Add `published_at` passthrough for recency-aware reranking:
  - Qdrant payload `notice_date` -> vector results -> `RetrievedContext.published_at`
  - Neo4j Event `notice_date` -> graph results -> `RetrievedContext.published_at`
  - Tavily web results: best-effort passthrough when provider returns a date field
  - fin_api: set `published_at=today` (avoid unintended decay)
- Writer prompt now includes `Published At:` when available (helps time-sensitive synthesis).
- Add deterministic test for Cross-Encoder + time decay reranking (monkeypatch scorer, no model download).
- Add reranker knobs to `backend/.env.example` and `app/core/config.py` and include `torch` + `transformers` in `backend/requirements.txt`.
--------------------------------------------------------------------------------

2026-03-17
- Introduce RAGAS-based automated evaluation (phase 1, no reference answers required):
  - CLI: `python -m app.eval.cli collect|evaluate|run`
  - Default metrics: `faithfulness`, `answer_relevancy`
  - Output: `samples.jsonl`, `per_sample.jsonl`, `summary.json`, `summary.md`
- Add evaluation modules:
  - `app/eval/collector.py`: run LangGraph agent and collect `{question, answer, contexts}` samples
  - `app/eval/ragas_runner.py`: convert samples to HF Dataset and run `ragas.evaluate()` via LangChain wrappers
  - `app/eval/reporting.py`: summarize metrics and write JSON/Markdown reports
  - `app/eval/io.py`: JSONL dataset IO helpers
- Add demo dataset + docs under `backend/evals/` for quick local runs.
- Fix DashScope evaluation compatibility:
  - Use ragas LLM wrapper `bypass_n=True` to avoid provider errors when metrics request `n>1` (e.g. `answer_relevancy` strictness).
  - Silence noisy ragas legacy-metric import deprecation warnings in the CLI output.
- Test/dev ergonomics:
  - Set pytest `--basetemp=backend/.pytest_tmp` to avoid Windows temp permission issues.
- Ignore generated eval reports and pytest temp dir via `.gitignore`.
--------------------------------------------------------------------------------

2026-03-17
- Fix RAGAS eval hanging/timeouts on long deep-research outputs: add answer/context truncation controls (`--max-contexts`, `--max-context-chars`, `--max-answer-chars`) and pass through to ragas dataset conversion.
- Improve DashScope/BaiLian compatibility for evaluation: `get_llm()` now supports `use_responses_api` and `extra_body`; eval forces `use_responses_api=false` + `enable_thinking=false` and lowers retries to 1.
- Verified `python -m app.eval.cli evaluate ...` and `python -m app.eval.cli run --max-items 1 ...` complete and write numeric `faithfulness`/`answer_relevancy`.
--------------------------------------------------------------------------------

2026-03-20
- Rework the research pipeline into a manager-worker architecture: manager reflection is capped at 3 rounds, workers run with tool whitelists, and worker outputs are compacted before returning.
- Add persistent task memory in Postgres for task/session/message/worker_run/event history so tasks can be recovered after frontend or backend restarts.
- Replace the in-memory research task store with DB-backed history APIs: task creation, task list, task detail, and SSE event streaming now read from the database.
- Keep the legacy linear retriever path as a compatibility fallback while the new manager-worker path powers the main workflow.
- Add backend tests for manager reflection, worker compaction, task history storage, and history API recovery.
--------------------------------------------------------------------------------

2026-03-21
- Design layered memory architecture for the research agent: working memory, task memory, episodic memory, and semantic memory.
- Keep manager compact internal as JSON Schema while keeping frontend output as Markdown reports.
- Add Markdown artifact persistence for worker worklogs and final reports so research experience stays readable and traceable.
- Set semantic memory scope to project-global shared memory with provenance and confidence tracking.
- Update memory disclosure policy so the manager can query task / episodic / semantic memory directly on demand.
- Switch compacting to incremental JSON updates by feeding the previous compact plus the current context window to the small compact model.
- Preserve the existing frontend display contract and keep Markdown as an additional side artifact in the workspace.
- Write the implementation plan for the layered memory system and lock the file/module boundaries before coding.
--------------------------------------------------------------------------------

2026-03-21
- Add Postgres-backed working memory snapshots, task memory states, and Markdown artifact metadata storage.
- Add `app.research.compact` for incremental compact updates and a dedicated compact-model LLM helper.
- Add direct manager memory bundle loading so the manager can read task / episodic / semantic memory without routing through workers.
- Persist worker worklogs and final reports as Markdown artifacts while keeping the existing research API response shape unchanged.
--------------------------------------------------------------------------------

2026-03-21
- Add explicit episodic-memory helpers backed by a dedicated Qdrant collection (`EPISODIC_QDRANT_COLLECTION`).
- Add explicit semantic-memory helpers backed by Neo4j `SemanticMemory` nodes for project-global stable facts.
- Add manager-friendly recall/store APIs in `app.research.memory` and keep the existing history bundle interface backward-compatible.
- Update backend env examples to include the episodic memory collection name.
--------------------------------------------------------------------------------

2026-03-21
- Add automatic memory sinking at task completion so worker worklogs become episodic memory and stable facts / report summaries become semantic memory.
- Add Neo4j property sanitization for nested metadata so memory writes can safely carry task context.
- Add `backend/setup.md` with startup instructions for databases, backend, frontend, and query submission.
--------------------------------------------------------------------------------

2026-03-21
- Add tool-level timeouts and concurrent worker tool execution to prevent frontend research requests from stalling on slow finance/web backends.
- Route legacy retriever fallbacks through the async tool path so `fin_api` queries no longer block the event loop.
- Preserve existing `web:` / `graph:` source prefixes while keeping `vector` and `fin_api` source handling compatible.
- Add timeout regression tests for worker finance lookups and legacy retriever fallback queries.
--------------------------------------------------------------------------------

2026-03-21
- Split tool timeouts by source so `web` and `vector` can wait longer than the old shared 8s cap.
- Keep the timeout helper overridable for tests and preserve legacy retriever compatibility.
- Add a regression test asserting `web` receives a longer default timeout than `vector`.
--------------------------------------------------------------------------------

2026-03-21
- Tighten `fin_api` symbol detection so short acronyms like `AI` inside natural-language questions no longer trigger ticker lookup.
- Make `fin_api` tool execution return `[]` when no real market data is available, instead of emitting placeholder evidence.
- Switch Tavily web search to a faster `fast` profile with a bounded provider timeout.
- Align the frontend SSE client with backend event names (`manager_plan`, `worker_results`, `final_report`, `memory_sink`) and stop closing the stream on transient errors.
- Add regression tests for the AI-chip false positive, empty `fin_api` returns, and web search defaults.
--------------------------------------------------------------------------------

# Directory Structure (Current)
```text
EconomyAgent/
  backend/
    setup.md
    .env.example
    app/
      api/
      core/
      eval/
      graph/
      research/
        __init__.py
        artifacts.py
        agents.py
        compact.py
        memory.py
        service.py
        store.py
      ingest/
        cli.py
        chunking/
        entities/
        parsers/
        pipelines/
          neo4j_backfill_from_qdrant.py
          neo4j_relation_extract_from_qdrant.py
          qdrant_backfill_bm25.py
        sources/
        stores/
      tools/
        bm25_sparse.py
      utils/
        cross_encoder.py
        reranker.py
    evals/
      datasets/
        demo_questions.jsonl
      README.md
    tests/
      test_bm25_sparse.py
      test_eval_collector.py
      test_eval_ragas_io.py
      test_memory_compact.py
      test_manager_worker_agents.py
      test_reranker_cross_encoder_time_decay.py
      test_reranker_rrf.py
      test_research_artifacts.py
      test_research_api_history.py
      test_research_memory_sink.py
      test_research_memory_store.py
      fixtures/
  docs/
    superpowers/
      plans/
        2026-03-21-memory-system-implementation.md
      specs/
        2026-03-21-memory-system-design.md
  docker-compose.yml
  top50_a_share.json
  top50_tech_a_share.json
  top50_tech_companies.json
  Process.md
  project_plan.md
```
