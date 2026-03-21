# Memory System Implementation Plan

> **For agentic workers:** REQUIRED: Use superpowers:subagent-driven-development (if subagents available) or superpowers:executing-plans to implement this plan. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add layered memory with direct manager memory lookup, incremental compact updates, and Markdown artifact persistence while keeping the existing frontend report contract unchanged.

**Architecture:** Working memory stays fully loaded into the prompt. Task memory lives in Postgres and is queried directly by the manager when needed. Episodic memory lives in Qdrant and semantic memory lives in Neo4j, both exposed through direct manager-side memory helpers. Compaction is incremental: the compact model receives the previous JSON compact plus the current context window and updates the JSON state. Worker worklogs and final reports are saved as Markdown artifacts on disk, while API responses remain the current report shape.

**Tech Stack:** Postgres, Qdrant, Neo4j, DashScope/Qwen, LangGraph, Markdown file artifacts, pytest

---

## File Structure

**Create**
- `backend/app/research/compact.py`  
  Incremental compact schema + merge/update helpers for manager and worker compaction.
- `backend/app/research/memory.py`  
  Working/task memory assembly plus direct manager lookup helpers for task, episodic, and semantic memory.
- `backend/app/research/artifacts.py`  
  Write Markdown worklogs/reports to `backend/artifacts/research/{task_id}/...` and persist artifact metadata.
- `backend/tests/test_memory_compact.py`  
  Incremental compact regression tests.
- `backend/tests/test_research_artifacts.py`  
  Markdown artifact persistence and recovery tests.

**Modify**
- `backend/app/core/config.py`  
  Add compact-model and artifact-path settings.
- `backend/.env.example`  
  Add `COMPACT_MODEL=qwen3.5-35b-a3b` and artifact path variables.
- `backend/app/core/llm.py`  
  Add a compact-model LLM helper that disables thinking and uses the shared compact model.
- `backend/app/graph/state.py`  
  Add working-memory/task-memory/compact fields needed by the manager state.
- `backend/app/graph/nodes/planner.py`  
  Load working memory fully and pass memory context into manager planning.
- `backend/app/research/agents.py`  
  Implement direct memory lookup, incremental compact updates, and Markdown report synthesis.
- `backend/app/research/service.py`  
  Assemble working memory, persist snapshots, and write Markdown artifacts during task execution.
- `backend/app/research/store.py`  
  Add Postgres tables/helpers for working memory snapshots, task memory state, and artifact metadata.
- `backend/app/tools/vector_qdrant.py`  
  Support episodic-memory retrieval/writes without changing existing domain retrieval behavior.
- `backend/app/tools/graph_neo4j.py`  
  Support semantic-memory retrieval/writes with provenance.
- `backend/app/api/routes.py`  
  Keep the frontend response shape stable while exposing any extra artifact metadata needed by history/detail views.
- `backend/tests/test_manager_worker_agents.py`  
  Update manager/worker expectations around direct memory lookup and compact behavior.
- `backend/tests/test_research_memory_store.py`  
  Extend persistence coverage for working memory snapshots and task memory state.
- `backend/tests/test_research_api_history.py`  
  Verify history/detail still returns the same report-form output while artifacts are preserved on disk.
- `Process.md`  
  Log the implementation and update the directory tree with this plan file.

---

## Chunk 1: Memory Primitives and Persistence

### Task 1: Add the memory schema module and Postgres tables

**Files:**
- Create: `backend/app/research/memory.py`
- Modify: `backend/app/research/store.py`
- Test: `backend/tests/test_research_memory_store.py`

- [ ] **Step 1: Write failing tests for working-memory snapshot and task-memory state round-trip**

```python
def test_working_memory_snapshot_round_trip():
    ...

def test_task_memory_state_round_trip():
    ...
```

- [ ] **Step 2: Run the focused store tests and confirm they fail**

Run: `pytest -q tests/test_research_memory_store.py -v`
Expected: FAIL because the new memory tables/helpers do not exist yet.

- [ ] **Step 3: Implement the new memory tables and helpers**

Add:
- working memory snapshot persistence
- task memory state persistence
- artifact metadata persistence
- a small `memory.py` schema/helper layer for the working/task memory shape

- [ ] **Step 4: Run the focused store tests again**

Run: `pytest -q tests/test_research_memory_store.py -v`
Expected: PASS.

- [ ] **Step 5: Commit the storage foundation**

```bash
git add backend/app/research/memory.py backend/app/research/store.py backend/tests/test_research_memory_store.py
git commit -m "Add memory persistence foundation"
```

### Task 2: Add artifact metadata support

**Files:**
- Create: `backend/app/research/artifacts.py`
- Modify: `backend/app/research/store.py`
- Test: `backend/tests/test_research_artifacts.py`

- [ ] **Step 1: Write a failing artifact test**

```python
def test_markdown_artifact_metadata_is_persisted():
    ...
```

- [ ] **Step 2: Run the new test and confirm it fails**

Run: `pytest -q tests/test_research_artifacts.py -v`
Expected: FAIL because the artifact writer is not implemented yet.

- [ ] **Step 3: Implement artifact write and metadata helpers**

Write Markdown files under:
- `backend/artifacts/research/{task_id}/...`

Persist metadata in Postgres:
- `task_id`
- `session_id`
- `worker_run_id`
- `artifact_type`
- `artifact_path`
- `markdown_content`
- `json_content`
- `evidence_refs`

- [ ] **Step 4: Re-run the artifact test**

Run: `pytest -q tests/test_research_artifacts.py -v`
Expected: PASS.

- [ ] **Step 5: Commit the artifact layer**

```bash
git add backend/app/research/artifacts.py backend/app/research/store.py backend/tests/test_research_artifacts.py
git commit -m "Add markdown artifact persistence"
```

---

## Chunk 2: Incremental Compact and Direct Memory Lookup

### Task 3: Add incremental compact helpers and shared compact-model config

**Files:**
- Create: `backend/app/research/compact.py`
- Modify: `backend/app/core/config.py`
- Modify: `backend/.env.example`
- Modify: `backend/app/core/llm.py`
- Modify: `backend/app/research/agents.py`
- Test: `backend/tests/test_memory_compact.py`

- [ ] **Step 1: Write failing tests for incremental compact updates**

```python
def test_incremental_compact_updates_only_delta_fields():
    ...
```

- [ ] **Step 2: Run the compact tests and confirm they fail**

Run: `pytest -q tests/test_memory_compact.py -v`
Expected: FAIL because the incremental merge helper does not exist yet.

- [ ] **Step 3: Implement the compact schema and merge/update protocol**

Use the shared compact model:
- `qwen3.5-35b-a3b`

Rules:
- previous JSON compact + current context window -> compact model
- validate against the JSON schema
- keep unchanged fields intact unless the new context contradicts them

- [ ] **Step 4: Wire a compact LLM helper into `llm.py`**

The helper should:
- use the shared compact model
- set temperature to `0`
- disable thinking
- keep retries low for deterministic compaction

- [ ] **Step 5: Re-run the compact tests**

Run: `pytest -q tests/test_memory_compact.py -v`
Expected: PASS.

- [ ] **Step 6: Commit the compact layer**

```bash
git add backend/app/research/compact.py backend/app/core/config.py backend/.env.example backend/app/core/llm.py backend/app/research/agents.py backend/tests/test_memory_compact.py
git commit -m "Add incremental compact flow"
```

### Task 4: Add direct manager memory lookup helpers

**Files:**
- Create: `backend/app/research/memory.py`
- Modify: `backend/app/graph/nodes/planner.py`
- Modify: `backend/app/research/agents.py`
- Modify: `backend/app/tools/vector_qdrant.py`
- Modify: `backend/app/tools/graph_neo4j.py`
- Modify: `backend/app/graph/state.py`
- Test: `backend/tests/test_manager_worker_agents.py`

- [ ] **Step 1: Write failing tests for direct memory lookup in the manager path**

```python
def test_manager_can_load_task_memory_without_worker():
    ...

def test_manager_can_query_semantic_and_episodic_memory_directly():
    ...
```

- [ ] **Step 2: Run the manager/worker tests and confirm they fail**

Run: `pytest -q tests/test_manager_worker_agents.py -v`
Expected: FAIL because the manager-side memory helpers are not wired in yet.

- [ ] **Step 3: Implement direct manager memory helpers**

Add direct helpers for:
- task memory
- episodic memory
- semantic memory

The manager may query these directly on demand; workers remain reserved for external/domain retrieval.

- [ ] **Step 4: Re-run the manager/worker tests**

Run: `pytest -q tests/test_manager_worker_agents.py -v`
Expected: PASS.

- [ ] **Step 5: Commit the manager memory lookup change**

```bash
git add backend/app/research/memory.py backend/app/graph/nodes/planner.py backend/app/research/agents.py backend/app/tools/vector_qdrant.py backend/app/tools/graph_neo4j.py backend/app/graph/state.py backend/tests/test_manager_worker_agents.py
git commit -m "Enable direct manager memory lookup"
```

---

## Chunk 3: Markdown Artifacts and Report Flow

### Task 5: Persist worker worklogs and final reports as Markdown artifacts

**Files:**
- Modify: `backend/app/research/service.py`
- Modify: `backend/app/api/routes.py`
- Modify: `backend/app/research/store.py`
- Test: `backend/tests/test_research_api_history.py`

- [ ] **Step 1: Write failing history/artifact tests**

```python
def test_history_detail_keeps_existing_report_shape():
    ...

def test_final_report_is_written_to_markdown_artifact():
    ...
```

- [ ] **Step 2: Run the history test and confirm it fails**

Run: `pytest -q tests/test_research_api_history.py -v`
Expected: FAIL because Markdown artifact persistence is not yet wired into task completion.

- [ ] **Step 3: Implement Markdown artifact writes during task execution**

Persist:
- worker worklog Markdown before compaction
- final report Markdown after synthesis

Keep the frontend output contract unchanged:
- the existing task detail / stream payloads still return the report-form output
- artifact paths are extra traceability data only

- [ ] **Step 4: Re-run the history test**

Run: `pytest -q tests/test_research_api_history.py -v`
Expected: PASS.

- [ ] **Step 5: Commit the report/artifact flow**

```bash
git add backend/app/research/service.py backend/app/api/routes.py backend/app/research/store.py backend/tests/test_research_api_history.py
git commit -m "Persist markdown research artifacts"
```

---

## Chunk 4: Finish, Verify, and Document

### Task 6: Update docs and run the full verification pass

**Files:**
- Modify: `Process.md`
- Modify: `backend/tests/test_research_memory_store.py`
- Modify: `backend/tests/test_research_api_history.py`
- Modify: `backend/tests/test_manager_worker_agents.py`

- [ ] **Step 1: Update `Process.md` with the implementation notes and directory tree**

- [ ] **Step 2: Run the full backend test suite**

Run: `cd backend; .\\venv\\Scripts\\python -m pytest -q`
Expected: PASS.

- [ ] **Step 3: Run bytecode compilation**

Run: `cd backend; .\\venv\\Scripts\\python -m compileall app`
Expected: PASS.

- [ ] **Step 4: Commit the completed feature**

```bash
git add Process.md
git commit -m "Complete memory system implementation"
```

