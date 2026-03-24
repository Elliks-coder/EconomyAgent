def test_extract_entities_codes_and_names():
    from app.ingest.entities.company_registry import CompanyRegistry
    from app.ingest.entities.extract import extract_entities

    registry = CompanyRegistry(code_to_name={"300750": "宁德时代", "002594": "比亚迪"})
    text = "宁德时代(300750)与比亚迪(002594)在动力电池领域竞争。"

    entities = extract_entities(text, registry=registry)
    assert entities["company_codes"] == ["300750", "002594"]
    assert entities["company_names"] == ["宁德时代", "比亚迪"]
    assert "宁德时代" in entities["mentioned_aliases"]
    assert "比亚迪" in entities["mentioned_aliases"]


def test_extract_entities_from_ticker_suffix():
    from app.ingest.entities.company_registry import CompanyRegistry
    from app.ingest.entities.extract import extract_entities

    registry = CompanyRegistry(code_to_name={"600000": "浦发银行"})
    text = "关注 600000.SH 的公告与财报披露。"

    entities = extract_entities(text, registry=registry)
    assert entities["company_codes"] == ["600000"]
    assert entities["company_names"] == ["浦发银行"]


def test_company_registry_can_load_from_top50_json_fixture():
    from pathlib import Path

    from app.ingest.entities.company_registry import load_company_registry_from_json

    p = Path(__file__).resolve().parent / "fixtures" / "top50_sample.json"
    reg = load_company_registry_from_json(p)
    assert reg.lookup_name("300750") == "宁德时代"
    assert reg.lookup_code("贵州茅台") == "600519"
