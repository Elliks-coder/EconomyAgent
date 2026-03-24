import os
import importlib
import uuid


def test_relation_extract_pipeline_writes_evidence_edges_to_neo4j(monkeypatch):
    """
    End-to-end-ish test (no external LLM):
    - seed a tiny Qdrant collection with 2 chunks
    - run relation extraction pipeline with a fake extractor
    - assert Neo4j has 2 evidence-level COOPERATES_WITH relationships
    """
    os.environ["DEMO_SEED"] = "false"
    os.environ["QDRANT_URL"] = os.environ.get("QDRANT_URL", "http://localhost:6335")
    os.environ["QDRANT_COLLECTION"] = f"fin_deep_research_test_rel_extract_{uuid.uuid4().hex[:8]}"

    os.environ["NEO4J_URI"] = os.environ.get("NEO4J_URI", "bolt://localhost:7689")
    os.environ["NEO4J_USER"] = os.environ.get("NEO4J_USER", "neo4j")
    os.environ["NEO4J_PASSWORD"] = os.environ.get("NEO4J_PASSWORD", "economyagent")

    import app.core.config as config

    importlib.reload(config)

    from qdrant_client import QdrantClient
    from qdrant_client.models import Distance, PointStruct, VectorParams

    from neo4j import GraphDatabase

    from app.ingest.entities.company_registry import CompanyRegistry

    # Module under test (to be implemented).
    import app.ingest.pipelines.neo4j_relation_extract_from_qdrant as pipeline

    importlib.reload(pipeline)

    client = QdrantClient(url=config.settings.QDRANT_URL, api_key=config.settings.QDRANT_API_KEY)
    col = config.settings.QDRANT_COLLECTION
    client.create_collection(
        collection_name=col,
        vectors_config=VectorParams(size=4, distance=Distance.COSINE),
    )

    code_a = f"TST{uuid.uuid4().hex[:6].upper()}"
    code_b = f"TST{uuid.uuid4().hex[:6].upper()}"

    base_payload = {
        "doc_id": f"cninfo:test:{uuid.uuid4().hex}",
        "chunk_kind": "pdf_markdown",
        "title": "Test Doc",
        "source": "cninfo",
        "source_url": "http://example.com/doc",
        "notice_date": "2026-03-15",
        "stock_code": code_a,
        "stock_name": "TestCoA",
        "company_nodes": [code_a, code_b],
    }
    texts = [
        "TestCoA与TestCoB签署战略合作协议，共同开发车联网产品。",
        "双方将持续合作推进项目落地。",
    ]
    points = []
    for i, t in enumerate(texts):
        payload = dict(base_payload)
        payload["chunk_index"] = i
        payload["text"] = t
        points.append(PointStruct(id=str(uuid.uuid4()), vector=[0.1, 0.2, 0.3, 0.4], payload=payload))
    client.upsert(collection_name=col, points=points)

    # Fake extractor returns one symmetric relation per chunk with evidence that must be a substring.
    def _fake_extractor(*, text: str, company_mentions, meta):
        return [
            {
                "type": "COOPERATES_WITH",
                "from": {"entity_type": "Company", "code": code_a, "name": "TestCoA"},
                "to": {"entity_type": "Company", "code": code_b, "name": "TestCoB"},
                "direction": "symmetric",
                "evidence": "合作" if "合作" in text else "签署战略合作协议",
                "confidence": 0.9,
                "attributes": {},
            }
        ]

    registry = CompanyRegistry(code_to_name={code_a: "TestCoA", code_b: "TestCoB"})
    stats = pipeline.extract_relations_to_neo4j_from_qdrant(
        max_points=50,
        sources=["cninfo"],
        min_confidence=0.6,
        registry=registry,
        anchor_codes={code_a},
        extractor=_fake_extractor,
    )
    assert stats["ingested_relations"] == 2

    driver = GraphDatabase.driver(
        config.settings.NEO4J_URI,
        auth=(config.settings.NEO4J_USER, config.settings.NEO4J_PASSWORD),
    )
    try:
            with driver.session() as session:
                rec = session.run(
                    """
                    MATCH (a:Company {code:$a})-[r:COOPERATES_WITH]-(b:Company {code:$b})
                    RETURN count(r) AS c
                    """,
                    a=code_a,
                    b=code_b,
                ).single()
            assert rec and int(rec.get("c") or 0) == 2
    finally:
        driver.close()


def test_relation_extract_pipeline_supports_person_product_and_industry_edges(monkeypatch):
    os.environ["DEMO_SEED"] = "false"
    os.environ["QDRANT_URL"] = os.environ.get("QDRANT_URL", "http://localhost:6335")
    os.environ["QDRANT_COLLECTION"] = f"fin_deep_research_test_rel_extract_{uuid.uuid4().hex[:8]}"

    os.environ["NEO4J_URI"] = os.environ.get("NEO4J_URI", "bolt://localhost:7689")
    os.environ["NEO4J_USER"] = os.environ.get("NEO4J_USER", "neo4j")
    os.environ["NEO4J_PASSWORD"] = os.environ.get("NEO4J_PASSWORD", "economyagent")

    import app.core.config as config

    importlib.reload(config)

    from qdrant_client import QdrantClient
    from qdrant_client.models import Distance, PointStruct, VectorParams

    from neo4j import GraphDatabase

    from app.ingest.entities.company_registry import CompanyRegistry

    import app.ingest.pipelines.neo4j_relation_extract_from_qdrant as pipeline

    importlib.reload(pipeline)

    client = QdrantClient(url=config.settings.QDRANT_URL, api_key=config.settings.QDRANT_API_KEY)
    col = config.settings.QDRANT_COLLECTION
    client.create_collection(
        collection_name=col,
        vectors_config=VectorParams(size=4, distance=Distance.COSINE),
    )

    code_a = f"TST{uuid.uuid4().hex[:6].upper()}"
    payload = {
        "doc_id": f"cninfo:test:{uuid.uuid4().hex}",
        "chunk_kind": "pdf_markdown",
        "chunk_index": 0,
        "title": "Test Doc",
        "source": "cninfo",
        "source_url": "http://example.com/doc2",
        "notice_date": "2026-03-15",
        "stock_code": code_a,
        "stock_name": "TestCoA",
        "company_nodes": [code_a],
        "text": "董事长张三表示，公司推出了产品Alpha，并属于机器人行业。",
    }
    client.upsert(
        collection_name=col,
        points=[PointStruct(id=str(uuid.uuid4()), vector=[0.1, 0.2, 0.3, 0.4], payload=payload)],
    )

    def _fake_extractor(*, text: str, company_mentions, meta):
        return [
            {
                "type": "LEADS",
                "from": {"entity_type": "Person", "name": "张三"},
                "to": {"entity_type": "Company", "code": code_a, "name": "TestCoA"},
                "direction": "forward",
                "evidence": "董事长张三",
                "confidence": 0.9,
                "attributes": {"title": "董事长"},
            },
            {
                "type": "DEVELOPS",
                "from": {"entity_type": "Company", "code": code_a, "name": "TestCoA"},
                "to": {"entity_type": "Product", "name": "产品Alpha"},
                "direction": "forward",
                "evidence": "推出了产品Alpha",
                "confidence": 0.9,
                "attributes": {},
            },
            {
                "type": "BELONGS_TO",
                "from": {"entity_type": "Company", "code": code_a, "name": "TestCoA"},
                "to": {"entity_type": "Industry", "name": "机器人行业"},
                "direction": "forward",
                "evidence": "属于机器人行业",
                "confidence": 0.9,
                "attributes": {},
            },
        ]

    registry = CompanyRegistry(code_to_name={code_a: "TestCoA"})
    stats = pipeline.extract_relations_to_neo4j_from_qdrant(
        max_points=20,
        sources=["cninfo"],
        min_confidence=0.6,
        registry=registry,
        anchor_codes={code_a},
        extractor=_fake_extractor,
    )
    assert stats["ingested_relations"] == 3

    driver = GraphDatabase.driver(
        config.settings.NEO4J_URI,
        auth=(config.settings.NEO4J_USER, config.settings.NEO4J_PASSWORD),
    )
    try:
        with driver.session() as session:
            rec = session.run(
                "MATCH (:Person {name:'张三'})-[:LEADS]->(:Company {code:$c}) RETURN count(*) AS c",
                c=code_a,
            ).single()
            assert rec and int(rec.get("c") or 0) >= 1
            rec2 = session.run(
                "MATCH (:Company {code:$c})-[:DEVELOPS]->(:Product {name:'产品Alpha'}) RETURN count(*) AS c",
                c=code_a,
            ).single()
            assert rec2 and int(rec2.get("c") or 0) >= 1
            rec3 = session.run(
                "MATCH (:Company {code:$c})-[:BELONGS_TO]->(:Industry {name:'机器人行业'}) RETURN count(*) AS c",
                c=code_a,
            ).single()
            assert rec3 and int(rec3.get("c") or 0) >= 1
    finally:
        driver.close()
