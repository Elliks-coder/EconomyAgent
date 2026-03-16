import importlib
import os
import uuid


def test_qdrant_store_upsert_is_idempotent_and_doc_filter_works():
    # Avoid external embedding calls in tests.
    os.environ["EMBEDDINGS_MODE"] = "local"
    os.environ["LOCAL_EMBEDDINGS_DIM"] = "64"
    os.environ["DEMO_SEED"] = "false"

    os.environ["QDRANT_URL"] = os.environ.get("QDRANT_URL", "http://localhost:6335")
    os.environ["QDRANT_COLLECTION"] = f"fin_deep_research_test_store_{uuid.uuid4().hex[:8]}"

    import app.core.config as config
    import app.tools.embeddings as embeddings

    # Module under test (not yet implemented in this RED stage).
    import app.ingest.stores.qdrant_store as qdrant_store  # noqa: F401

    importlib.reload(config)
    importlib.reload(embeddings)
    importlib.reload(qdrant_store)

    doc_id = "AN_TEST_0001"
    chunks = ["第一段内容", "第二段内容"]
    metas = [
        {"chunk_kind": "notice_content", "chunk_index": 0},
        {"chunk_kind": "notice_content", "chunk_index": 1},
    ]

    ids1 = qdrant_store.upsert_text_chunks(
        doc_id=doc_id,
        title="测试公告标题",
        chunks=chunks,
        chunk_metadatas=metas,
        payload_common={
            "doc_type": "announcement",
            "source": "eastmoney",
            "source_url": "https://data.eastmoney.com/notices/detail/688584/AN_TEST_0001.html",
            "stock_code": "688584",
            "stock_name": "上海合晶",
        },
    )
    assert len(ids1) == 2
    assert all(str(i) for i in ids1)

    # Upserting the same doc again should not create duplicates (deterministic IDs).
    ids2 = qdrant_store.upsert_text_chunks(
        doc_id=doc_id,
        title="测试公告标题",
        chunks=chunks,
        chunk_metadatas=metas,
        payload_common={
            "doc_type": "announcement",
            "source": "eastmoney",
            "source_url": "https://data.eastmoney.com/notices/detail/688584/AN_TEST_0001.html",
            "stock_code": "688584",
            "stock_name": "上海合晶",
        },
    )
    assert ids2 == ids1

    assert qdrant_store.doc_has_points(doc_id) is True
    assert qdrant_store.count_doc_points(doc_id) == 2

    # Sanity: collection exists.
    from qdrant_client import QdrantClient

    client = QdrantClient(url=config.settings.QDRANT_URL, api_key=config.settings.QDRANT_API_KEY)
    assert client.collection_exists(config.settings.QDRANT_COLLECTION) is True


def test_qdrant_store_doc_has_chunk_kind_and_count_by_kind_work():
    os.environ["EMBEDDINGS_MODE"] = "local"
    os.environ["LOCAL_EMBEDDINGS_DIM"] = "32"
    os.environ["DEMO_SEED"] = "false"

    os.environ["QDRANT_URL"] = os.environ.get("QDRANT_URL", "http://localhost:6335")
    os.environ["QDRANT_COLLECTION"] = f"fin_deep_research_test_store_{uuid.uuid4().hex[:8]}"

    import app.core.config as config
    import app.tools.embeddings as embeddings
    import app.ingest.stores.qdrant_store as qdrant_store

    importlib.reload(config)
    importlib.reload(embeddings)
    importlib.reload(qdrant_store)

    doc_id = "DOC_KIND_0001"
    chunks = ["A", "B"]
    metas = [
        {"chunk_kind": "notice_content", "chunk_index": 0},
        {"chunk_kind": "notice_content", "chunk_index": 1},
    ]
    qdrant_store.upsert_text_chunks(
        doc_id=doc_id,
        title="t",
        chunks=chunks,
        chunk_metadatas=metas,
        payload_common={"source": "test"},
    )

    assert qdrant_store.count_doc_points_by_kind(doc_id, "notice_content") == 2
    assert qdrant_store.doc_has_chunk_kind(doc_id, "notice_content") is True
    assert qdrant_store.doc_has_chunk_kind(doc_id, "pdf_markdown") is False

