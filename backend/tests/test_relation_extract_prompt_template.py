import importlib


def test_relation_extract_llm_prompt_template_accepts_only_payload(monkeypatch):
    """
    Regression test:
    The system prompt contains many JSON braces `{...}`. ChatPromptTemplate treats
    braces as variables unless escaped. We avoid this by passing the system prompt
    as a single template variable.
    """
    import app.ingest.pipelines.neo4j_relation_extract_from_qdrant as pipeline

    importlib.reload(pipeline)

    from langchain_core.runnables import RunnableLambda

    def _fake_get_llm(*args, **kwargs):
        return RunnableLambda(lambda _messages: '{"relations": []}')

    monkeypatch.setattr(pipeline, "get_llm", _fake_get_llm)

    rels = pipeline._extract_relations_with_llm(
        text="TestCoA与TestCoB签署战略合作协议。",
        company_mentions=[],
        meta={},
        model="qwen3.5-flash",
    )
    assert rels == []

