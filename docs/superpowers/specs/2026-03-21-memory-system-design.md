# Memory System Layering Design

**Date:** 2026-03-21

## Goal
Introduce a layered memory system for the manager-worker research stack:

- **Working memory**: full context loaded into the prompt.
- **Task memory**: task-level state stored in Postgres and queried on demand.
- **Episodic memory**: past actions, reasons, outcomes, and evidence stored in Qdrant.
- **Semantic memory**: stable reusable knowledge and preferences stored in Neo4j.
- **Markdown artifacts**: worker worklogs and final reports preserved for traceability.

The manager remains an orchestrator for research tasks, but it can directly query memory layers on demand.
All external/domain retrieval remains in workers with tool whitelists.

## Non-Goals

- No user-account-based memory partitioning in phase 1.
- No free-form chain-of-thought persistence.
- No replacement of existing retrieval sources.
- No exposed JSON compact payload in the frontend response.
- No change to the current frontend display contract.

--------------------------------------------------------------------------------

## Current State

The project already has:

- `backend/app/research/store.py` for task/session/message/event/worker persistence.
- `backend/app/research/agents.py` for manager planning, worker execution, and synthesis.
- `backend/app/research/service.py` for task execution and history helpers.
- Existing history APIs for task list/detail/stream.

This spec extends that foundation instead of replacing it.

--------------------------------------------------------------------------------

## Proposed Architecture

```mermaid
flowchart LR
  U[User Query] --> WM[Working Memory]
  WM --> M[Manager Agent]

  M --> TM[Task Memory / Postgres]
  M --> EM[Episodic Memory / Qdrant]
  M --> SM[Semantic Memory / Neo4j]

  M -->|domain work| DW[Domain Worker(s)]
  DW --> ART[Markdown Artifacts]
  DW --> WC[Worker Compact]
  WC --> M

  M --> SYN[Synthesis]
  SYN --> FR[Final Markdown Report]
  FR --> ART
```

### Policy

- **Working memory** is the only layer fully loaded into the prompt.
- **Task / episodic / semantic** memory are retrieved only when needed.
- The manager decides whether information is sufficient.
- If not, the manager directly queries the needed memory layer.
- Workers are only used for external/domain retrieval, not for memory lookup.
- Compaction is incremental: the compact model receives the prior JSON compact plus the current context window and updates the JSON state.
- The manager produces JSON compact internally and Markdown output externally.

--------------------------------------------------------------------------------

## Memory Layers

### 1) Working Memory

Purpose:

- Current goal
- Constraints
- Current plan
- Recent bugs or errors
- Recent 5 turns of dialogue
- Latest manager compact

Storage:

- In-process cache for fast access.
- Postgres snapshot for recovery after restart.
- The latest working memory snapshot is merged incrementally from the previous snapshot plus the latest turns/errors.

Load rule:

- Entire working memory is injected into the prompt.

Suggested structure:

- `current_goal: str`
- `constraints: list[str]`
- `current_plan: object`
- `recent_errors: list[object]`
- `recent_turns: list[object]`
- `last_manager_compact: object`

### 2) Task Memory

Purpose:

- Global goal
- Global plan
- Current progress
- Known facts
- Open questions

Storage:

- Postgres, task-scoped.

Suggested fields:

- `task_id`
- `global_goal`
- `global_plan`
- `current_progress`
- `known_facts`
- `open_questions`
- `last_report_markdown`
- `last_worker_artifacts`

Task memory is the main recovery source after process restart.

### 3) Episodic Memory

Purpose:

- What was done
- Why it was done
- What happened
- What evidence supported the result

Storage:

- Qdrant collection for episodic recall.

Recommended payload:

- `task_id`
- `session_id`
- `worker_run_id`
- `episode_type`
- `what`
- `why`
- `result`
- `evidence_refs`
- `tags`
- `company_nodes`
- `published_at`

Retrieval use:

- Similar past investigations
- Repeated failures
- Evidence reuse
- The manager may query episodic memory directly when it needs prior task traces or evidence patterns.

### 4) Semantic Memory

Purpose:

- Stable reusable knowledge
- Project-level preferences
- Durable facts that should outlive a single task

Storage:

- Neo4j, project-global scope.

Scope rule:

- Phase 1 is **project-wide shared memory**.
- No user account partitioning.
- Every write must carry provenance:
  - `source_task_id`
  - `evidence_refs`
  - `confidence`

Write gate:

- Only high-confidence, reusable, non-contradictory facts are written.
- Low-confidence or task-specific claims stay in task memory or episodic memory.
- The manager may query semantic memory directly when it needs reusable project-level knowledge.

--------------------------------------------------------------------------------

## Markdown Artifact Layer

We keep a human-readable trail in Markdown so experience is preserved and auditable.

### Worker artifacts

Each worker should save a Markdown worklog before compaction:

- `artifact_type = worker_worklog_md`
- concise findings
- evidence refs
- unresolved questions
- recommended next steps

Markdown files are stored as side artifacts in a project artifact folder
for example `backend/artifacts/research/{task_id}/...`, and a metadata record is stored in Postgres for recovery.

### Final report

The manager's final user-facing output is Markdown:

- summary
- key findings
- evidence
- risks / caveats
- next steps

Important:

- The manager's **internal compact** still uses the JSON Schema below.
- The frontend still receives the same report-form output as today.
- The Markdown report is additionally persisted as a file artifact for traceability.

### Manager compact schema

```json
{
  "task_goal": "",
  "done_condition": "",
  "constraints": [],
  "confirmed_facts": [],
  "assumptions": [],
  "decisions": [],
  "failed_attempts": [],
  "open_questions": [],
  "progress": [],
  "next_steps": [],
  "artifacts": [],
  "evidence_refs": []
}
```

### Incremental compact protocol

The compact model must not rewrite the JSON state from scratch.

Instead:

1. Load the previous compact JSON.
2. Append the current context window.
3. Ask the small compact model to merge, refine, and update the JSON.
4. Validate the output against the schema.

This applies to both manager compact and worker compact flows.

--------------------------------------------------------------------------------

## Retrieval and Disclosure Policy

1. Manager loads working memory fully.
2. Manager self-checks whether task memory is enough.
3. If not enough, manager directly queries task / episodic / semantic memory.
4. Workers are only used for external/domain retrieval.
5. Worker returns compact data plus a Markdown worklog.
6. Manager updates working memory and continues planning.

This keeps disclosure gradual without giving the manager direct access to all retrieval backends.

--------------------------------------------------------------------------------

## Suggested Data Model

### Postgres

Add or extend tables for:

- working memory snapshots
- task memory state
- Markdown artifacts

Recommended artifact table:

- `artifact_id UUID PK`
- `task_id TEXT`
- `session_id UUID`
- `worker_run_id UUID NULL`
- `artifact_type TEXT`
- `title TEXT`
- `artifact_path TEXT`
- `markdown_content TEXT`
- `json_content JSONB`
- `evidence_refs JSONB`
- `created_at TIMESTAMPTZ`

### Qdrant

Use a dedicated episodic collection with chunk-style payloads and dense embeddings.

### Neo4j

Store semantic assertions as graph facts with provenance edges to task/evidence objects.

--------------------------------------------------------------------------------

## Prompt Assembly

Prompt order:

1. system instructions
2. working memory
3. task memory summary
4. retrieved episodic snippets
5. retrieved semantic facts
6. current user query
7. tool and output constraints

Prompt rules:

- keep working memory compact but complete
- prefer evidence refs over long quotes
- do not include raw hidden reasoning
- use structured output for manager compact
- compact updates must be incremental, not full rewrites

--------------------------------------------------------------------------------

## Testing

Minimum tests:

- working memory snapshot round-trip
- task memory persistence and recovery
- episodic write/read and recall
- semantic write gate and provenance
- manager compact JSON schema output
- frontend-facing Markdown report generation
- incremental compact merge behavior
- restart recovery from task history

--------------------------------------------------------------------------------

## Rollout

Phase 1:

- add working memory snapshots
- add Markdown artifact persistence
- keep task memory in Postgres
- add direct manager memory lookup tools

Phase 2:

- add episodic memory retrieval/writes
- add memory worker tool path

Phase 3:

- add semantic extraction and Neo4j writes
- add semantic retrieval tools

Phase 4:

- expose richer history/detail APIs for the frontend
