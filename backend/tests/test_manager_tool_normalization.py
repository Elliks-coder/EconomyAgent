from __future__ import annotations


def test_disclosure_heavy_worker_contract_drops_fin_api():
    import app.research.agents as agents

    contract = agents._normalize_worker_task_contract(
        {
            "worker_name": "financial_guidance_worker",
            "sub_query": "Extract BYD's official 2025 financial guidance from the 2024 annual report and investor presentation.",
            "allowed_tools": ["fin_api", "web"],
            "done_condition": "Confirm explicit 2025 guidance from annual report disclosures.",
            "constraints": ["Prioritize official disclosures"],
        },
        index=1,
        original_query="Analyze BYD 2025 strategy",
    )

    assert contract["allowed_tools"] == ["web", "crawler"]


def test_market_metric_worker_contract_keeps_fin_api():
    import app.research.agents as agents

    contract = agents._normalize_worker_task_contract(
        {
            "worker_name": "valuation_worker",
            "sub_query": "Analyze BYD's 52-week price trend and market cap changes.",
            "allowed_tools": ["fin_api", "web"],
            "done_condition": "Confirm price trend and market cap direction with at least one chart.",
            "constraints": ["Use market data"],
        },
        index=1,
        original_query="Analyze BYD valuation",
    )

    assert "fin_api" in contract["allowed_tools"]
