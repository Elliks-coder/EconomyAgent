# Qdrant Hybrid BM25 (Dense + Sparse) Implementation Plan

> **For agentic workers:** REQUIRED: Use superpowers:executing-plans to implement this plan. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Store BM25 sparse vectors alongside dense embeddings in the same Qdrant Point, retrieve as two ranked lists (dense + bm25), and apply global RRF fusion across all retrieval sources.

**Architecture:** Create a new hybrid Qdrant collection with named vectors `dense` + sparse vectors `bm25` (IDF modifier). Ingestion upserts both vectors per chunk. Retrieval queries Qdrant twice per vector subquery (dense + bm25) and emits both lists. The final reranker performs global RRF across Qdrant/graph/web/fin_api.

**Tech Stack:** qdrant-client, fastembed, jieba, pytest

---

## File Structure

**Create**
- `backend/app/tools/bm25_sparse.py`  
  Normalize text for BM25 (jieba tokenization) + FastEmbed sparse vector builder.
- `backend/app/ingest/pipelines/qdrant_backfill_bm25.py`  
  Scroll points from legacy dense-only collection, compute bm25 sparse, and upsert into hybrid collection (no re-embedding).

**Modify**
- `backend/requirements.txt`  
  Add `fastembed` and `jieba`.
- `backend/.env.example`  
  Recommend `QDRANT_COLLECTION=fin_deep_research_hybrid` for new runs.
- `backend/app/ingest/stores/qdrant_store.py`  
  Create hybrid collections + upsert dense+bm25 vectors when supported.
- `backend/app/tools/vector_qdrant.py`  
  Create hybrid collection for demo seed + query dense and bm25 lists.
- `backend/app/graph/nodes/retriever.py`  
  Vector tool should emit both dense + bm25 contexts (still one tool).
- `backend/app/utils/reranker.py`  
  Replace naive score sort with global RRF fusion.
- `backend/app/ingest/cli.py`  
  Add `qdrant-backfill-bm25` subcommand.
- `Process.md`  
  Append an entry for this feature (and update directory tree only if structure changes).

**Tests**
- `backend/tests/test_bm25_sparse.py`
- `backend/tests/test_reranker_rrf.py`
- `backend/tests/test_vector_qdrant.py` (adjust expectations for bm25 presence in demo mode)
- `backend/tests/test_ingest_cli.py` (add backfill dispatch test)

---

## Chunk 1: BM25 Sparse Builder (Tokenization + FastEmbed)

### Task 1: Add BM25 normalization + sparse vector builder

**Files:**
- Create: `backend/app/tools/bm25_sparse.py`
- Test: `backend/tests/test_bm25_sparse.py`

- [ ] **Step 1: Write failing tests for normalization and sparse embedding output**
```python
def test_normalize_for_bm25_lowercases_ascii():
    from app.tools.bm25_sparse import normalize_for_bm25
    assert normalize_for_bm25("Tesla Supply Chain") == "tesla supply chain"


def test_normalize_for_bm25_splits_chinese_into_space_tokens():
    from app.tools.bm25_sparse import normalize_for_bm25
    out = normalize_for_bm25("比亚迪年度报告")
    assert isinstance(out, str)
    assert " " in out
    assert len(out.split()) >= 2


def test_bm25_embed_texts_returns_sparse_vectors():
    from app.tools.bm25_sparse import bm25_embed_texts
    vecs = bm25_embed_texts(["tesla supply chain"])
    assert len(vecs) == 1
    v = vecs[0]
    assert len(v.indices) == len(v.values)
    assert len(v.indices) > 0
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest -q backend/tests/test_bm25_sparse.py`  
Expected: FAIL (module missing)

- [ ] **Step 3: Implement `bm25_sparse.py`**
```python
from __future__ import annotations

import re
from functools import lru_cache
from typing import List

import jieba
from fastembed import SparseTextEmbedding
from qdrant_client.models import SparseVector


_CJK_RE = re.compile(r"[\\u4e00-\\u9fff]")


def normalize_for_bm25(text: str) -> str:
    t = (text or "").strip()
    if not t:
        return ""
    if _CJK_RE.search(t):
        toks = [x.strip() for x in jieba.cut(t, cut_all=False) if x and x.strip()]
        return " ".join(toks)
    return " ".join(t.lower().split())


@lru_cache(maxsize=1)
def _bm25_model() -> SparseTextEmbedding:
    return SparseTextEmbedding(model_name="Qdrant/bm25")


def bm25_embed_texts(texts: List[str]) -> List[SparseVector]:
    if not texts:
        return []
    normed = [normalize_for_bm25(t) for t in texts]
    out: List[SparseVector] = []
    for emb in _bm25_model().embed(normed):
        out.append(SparseVector(indices=list(emb.indices), values=list(emb.values)))
    return out
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest -q backend/tests/test_bm25_sparse.py`  
Expected: PASS

- [ ] **Step 5: Commit**
```bash
git add backend/app/tools/bm25_sparse.py backend/tests/test_bm25_sparse.py
git commit -m "feat: add bm25 sparse embedding helper (fastembed + jieba)"
```

---

## Chunk 2: Hybrid Qdrant Collection + Upsert Dense+BM25

### Task 2: Update Qdrant store to create hybrid collections and upsert both vectors

**Files:**
- Modify: `backend/app/ingest/stores/qdrant_store.py`
- Test: `backend/tests/test_qdrant_store.py`

- [ ] **Step 1: Extend/adjust tests to assert upsert still works with new schema**
Add an assertion that collection exists and doc points count stays correct (existing test is fine; add one more check):
```python
from qdrant_client import QdrantClient
from app.core.config import settings

client = QdrantClient(url=settings.QDRANT_URL, api_key=settings.QDRANT_API_KEY)
assert client.collection_exists(settings.QDRANT_COLLECTION)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest -q backend/tests/test_qdrant_store.py`  
Expected: FAIL (schema mismatch / missing bm25 helper)

- [ ] **Step 3: Implement hybrid creation + upsert in `qdrant_store.py`**
Key changes:
1. Create hybrid collection when missing:
```python
client.create_collection(
    collection_name=collection,
    vectors_config={"dense": VectorParams(size=vector_size, distance=Distance.COSINE)},
    sparse_vectors_config={"bm25": SparseVectorParams(modifier=Modifier.IDF)},
)
```
2. Detect legacy single-vector collections and fall back to dense-only upserts:
```python
info = client.get_collection(collection_name=collection)
is_named = isinstance(getattr(info.config.params, "vectors", None), dict)
has_sparse = bool(getattr(info.config.params, "sparse_vectors", None))
hybrid = bool(is_named and has_sparse)
```
3. Upsert vectors:
```python
from app.tools.bm25_sparse import bm25_embed_texts

bm25_vecs = bm25_embed_texts(chunks)
vector = {"dense": dense_vec, "bm25": bm25_vecs[idx]} if hybrid else dense_vec
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest -q backend/tests/test_qdrant_store.py`  
Expected: PASS

- [ ] **Step 5: Commit**
```bash
git add backend/app/ingest/stores/qdrant_store.py backend/tests/test_qdrant_store.py
git commit -m "feat: upsert dense+bm25 vectors into hybrid qdrant collection"
```

---

## Chunk 3: Qdrant Retrieval (Dense + BM25 Two-List Emit)

### Task 3: Update `vector_qdrant.py` to query both modes and seed demo docs with bm25

**Files:**
- Modify: `backend/app/tools/vector_qdrant.py`
- Test: `backend/tests/test_vector_qdrant.py`

- [ ] **Step 1: Update test to expect bm25 results exist in DEMO_SEED mode**
```python
results = vector_qdrant.search_vector("Tesla supply chain", max_results=8)
assert any(str(r["source"]).startswith("qdrant:bm25:") for r in results)
assert any(str(r["source"]).startswith("qdrant:dense:") for r in results)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest -q backend/tests/test_vector_qdrant.py`  
Expected: FAIL

- [ ] **Step 3: Implement hybrid collection creation and two-query retrieval**
Implementation notes:
- `_ensure_collection()` creates hybrid collection when missing (same schema as store).
- `_maybe_seed_demo()` upserts demo points with both vectors:
```python
from app.tools.bm25_sparse import bm25_embed_texts

dense_vecs = embed_texts([d["text"] for d in DEMO_DOCS])
bm25_vecs = bm25_embed_texts([d["text"] for d in DEMO_DOCS])

points: list[PointStruct] = []
for i, doc in enumerate(DEMO_DOCS):
    payload = {
        "title": doc["title"],
        "text": doc["text"],
        "source": "demo_seed",
        "doc_id": doc["id"],
    }
    points.append(
        PointStruct(
            id=i + 1,
            vector={"dense": dense_vecs[i], "bm25": bm25_vecs[i]},
            payload=payload,
        )
    )

client.upsert(collection_name=collection, points=points)
```
- `search_vector()` does:
  - dense query:
```python
dense_hits = client.query_points(
    collection_name=collection,
    query=dense_query,
    using="dense",
    query_filter=q_filter,
    limit=max_results,
    with_payload=True,
).points or []
```
  - bm25 query:
```python
bm25_query = bm25_embed_texts([query])[0]
bm25_hits = client.query_points(
    collection_name=collection,
    query=bm25_query,
    using="bm25",
    query_filter=q_filter,
    limit=max_results,
    with_payload=True,
).points or []
```
  - merges both lists (still returns `List[Dict]` for backwards compatibility)
- Each returned item uses a stable source ID:
  - `qdrant:dense:<collection>:<point_id>`
  - `qdrant:bm25:<collection>:<point_id>`

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest -q backend/tests/test_vector_qdrant.py`  
Expected: PASS

- [ ] **Step 5: Commit**
```bash
git add backend/app/tools/vector_qdrant.py backend/tests/test_vector_qdrant.py
git commit -m "feat: add qdrant bm25 keyword recall alongside dense recall"
```

---

## Chunk 4: Global RRF Fusion (Cross-Tool)

### Task 4: Replace naive rerank with global RRF

**Files:**
- Modify: `backend/app/utils/reranker.py`
- Test: `backend/tests/test_reranker_rrf.py`

- [ ] **Step 1: Write failing tests for RRF behavior**
```python
from app.graph.state import RetrievedContext
from app.utils.reranker import rerank_contexts


def test_rrf_fuses_duplicates_higher():
    q = "tesla"
    ctxs = [
        RetrievedContext(content="A", source="qdrant:dense:col:1", score=0.99),
        RetrievedContext(content="A2", source="qdrant:bm25:col:1", score=0.50),  # same canonical doc
        RetrievedContext(content="B", source="web:https://example.com/b", score=0.80),
    ]
    out = rerank_contexts(ctxs, q)
    assert out[0].source.startswith("qdrant:")
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest -q backend/tests/test_reranker_rrf.py`  
Expected: FAIL

- [ ] **Step 3: Implement RRF in `reranker.py`**
Implementation outline:
- Compute `group_key` by `ctx.source` prefix:
  - `qdrant:dense:` -> `qdrant_dense`
  - `qdrant:bm25:` -> `qdrant_bm25`
  - `neo4j:` or `graph:` -> `graph`
  - `web:` or `http(s)://` -> `web`
  - `fin_api:` -> `fin_api`
- Compute `canonical_key` to dedup:
  - `qdrant:<mode>:<collection>:<id>` -> `qdrant:<collection>:<id>`
  - `web:<url>` / `graph:<url>` -> `<url>`
  - default -> full `source`
- For each group list, rank by `(-score, original_index)` and add `1/(k+rank)` to canonical key.
- Emit top 10 contexts, setting `score` to fused rrf score.

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest -q backend/tests/test_reranker_rrf.py`  
Expected: PASS

- [ ] **Step 5: Commit**
```bash
git add backend/app/utils/reranker.py backend/tests/test_reranker_rrf.py
git commit -m "feat: global rrf fusion across retrieval sources"
```

---

## Chunk 5: Retriever Integration (Emit Tool-Prefixed Source IDs)

### Task 5: Ensure each tool emits identifiable source prefixes for grouping

**Files:**
- Modify: `backend/app/graph/nodes/retriever.py`
- Test: `backend/tests/test_retriever_multi_route.py`

- [ ] **Step 1: Update/extend retriever test to ensure prefixed sources exist**
Add assertions that at least one context source starts with `qdrant:` and that web/graph/fin_api sources are prefixed if present.

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest -q backend/tests/test_retriever_multi_route.py`  
Expected: FAIL

- [ ] **Step 3: Implement source prefixing in retriever**
Examples:
- Web: `source=f"web:{item['source']}"`
- Fin API: `source=f"fin_api:{ticker}"`
- Graph: `source=f"graph:{item['source']}"`
- Vector: keep `qdrant:*` sources produced by `vector_qdrant`

- [ ] **Step 4: Run tests to verify pass**

Run: `pytest -q backend/tests/test_retriever_multi_route.py`  
Expected: PASS

- [ ] **Step 5: Commit**
```bash
git add backend/app/graph/nodes/retriever.py backend/tests/test_retriever_multi_route.py
git commit -m "feat: prefix retrieved context sources for global rrf grouping"
```

---

## Chunk 6: CLI Backfill (Legacy Dense -> Hybrid Dense+BM25)

### Task 6: Add a backfill pipeline + CLI subcommand (no re-embedding)

**Files:**
- Create: `backend/app/ingest/pipelines/qdrant_backfill_bm25.py`
- Modify: `backend/app/ingest/cli.py`
- Test: `backend/tests/test_ingest_cli.py`

- [ ] **Step 1: Write failing CLI dispatch test**
```python
def test_ingest_cli_dispatches_to_qdrant_backfill_bm25(monkeypatch):
    import app.ingest.cli as cli
    called = {"ran": False}

    def _fake_backfill(**kwargs):
        called["ran"] = True
        assert kwargs["src_collection"] == "a"
        assert kwargs["dst_collection"] == "b"
        assert kwargs["batch_size"] == 123
        return {"copied": 0}

    monkeypatch.setattr(cli, "backfill_qdrant_bm25", _fake_backfill)
    code = cli.main(["qdrant-backfill-bm25", "--src", "a", "--dst", "b", "--batch-size", "123"])
    assert code == 0
    assert called["ran"] is True
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest -q backend/tests/test_ingest_cli.py -k backfill_bm25`  
Expected: FAIL

- [ ] **Step 3: Implement pipeline `backfill_qdrant_bm25`**
Behavior:
- Create dst hybrid collection if missing (schema from spec)
- Scroll src points with payload + vectors:
```python
offset = None
while True:
    records, offset = client.scroll(
        collection_name=src,
        with_vectors=True,
        with_payload=True,
        limit=batch_size,
        offset=offset,
    )
    if not records:
        break

    texts = [str((r.payload or {}).get("text") or "") for r in records]
    bm25_vecs = bm25_embed_texts(texts)

    points: list[PointStruct] = []
    for i, r in enumerate(records):
        payload = r.payload or {}
        vec = r.vector
        dense_vec = vec.get("dense") if isinstance(vec, dict) else vec
        if dense_vec is None:
            continue
        points.append(
            PointStruct(
                id=r.id,
                vector={"dense": dense_vec, "bm25": bm25_vecs[i]},
                payload=payload,
            )
        )

    if points:
        client.upsert(collection_name=dst, points=points)

    if offset is None:
        break
```
- For each record:
  - dense vector from record.vector (legacy list or named dict)
  - bm25 sparse from payload["text"]
  - upsert into dst with same `id` and payload
- Print progress every N batches

- [ ] **Step 4: Wire CLI subcommand**
Command example:
```bash
python -m app.ingest.cli qdrant-backfill-bm25 --src fin_deep_research --dst fin_deep_research_hybrid --batch-size 128 --limit 0
```

- [ ] **Step 5: Run tests to verify pass**

Run: `pytest -q backend/tests/test_ingest_cli.py -k backfill_bm25`  
Expected: PASS

- [ ] **Step 6: Commit**
```bash
git add backend/app/ingest/pipelines/qdrant_backfill_bm25.py backend/app/ingest/cli.py backend/tests/test_ingest_cli.py
git commit -m "feat: add qdrant bm25 backfill cli for hybrid migration"
```

---

## Chunk 7: Docs + Process Log + Full Verification

### Task 7: Update env example + Process.md, then run full test suite

**Files:**
- Modify: `backend/.env.example`
- Modify: `Process.md`

- [ ] **Step 1: Update `.env.example`**
Set recommended default:
```env
QDRANT_COLLECTION=fin_deep_research_hybrid
```

- [ ] **Step 2: Append Process.md entry**
Use the required separator line and mention:
- hybrid collection name
- bm25 sparse vectors via fastembed
- global RRF reranker
- new CLI backfill command

- [ ] **Step 3: Run full tests**

Run (from `backend/`): `pytest -q`  
Expected: PASS

- [ ] **Step 4: Commit**
```bash
git add backend/.env.example Process.md
git commit -m "docs: document hybrid qdrant bm25 config and process log"
```
