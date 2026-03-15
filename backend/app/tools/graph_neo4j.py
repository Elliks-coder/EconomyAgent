from __future__ import annotations

from typing import Any, Dict, List

from neo4j import GraphDatabase

from app.core.config import settings


def _driver():
    return GraphDatabase.driver(
        settings.NEO4J_URI,
        auth=(settings.NEO4J_USER, settings.NEO4J_PASSWORD),
    )


def _ensure_demo_seed() -> None:
    """
    Idempotently seeds a small demo graph so graph retrieval returns something immediately.
    """
    if not settings.DEMO_SEED:
        return

    driver = _driver()
    try:
        with driver.session() as session:
            existing = session.run(
                "MATCH (n:Company {demo:true}) RETURN count(n) AS c"
            ).single()
            if existing and (existing.get("c") or 0) > 0:
                return

            # Demo companies + relationships (small but illustrative).
            session.run(
                """
                MERGE (catl:Company {name:'宁德时代', ticker:'300750.SZ', demo:true})
                MERGE (tesla:Company {name:'Tesla', ticker:'TSLA', demo:true})
                MERGE (byd:Company {name:'比亚迪', ticker:'002594.SZ', demo:true})
                MERGE (nvidia:Company {name:'NVIDIA', ticker:'NVDA', demo:true})
                MERGE (apple:Company {name:'Apple', ticker:'AAPL', demo:true})

                MERGE (catl)-[:SUPPLIES {product:'Battery', demo:true}]->(tesla)
                MERGE (catl)-[:SUPPLIES {product:'Battery', demo:true}]->(apple)
                MERGE (byd)-[:COMPETES_WITH {domain:'EV', demo:true}]->(tesla)
                MERGE (nvidia)-[:SUPPLIES {product:'GPU', demo:true}]->(apple)
                """
            )
    finally:
        driver.close()


def search_graph(query: str, max_results: int = 5) -> List[Dict[str, Any]]:
    """
    Graph search against Neo4j demo graph. Returns a standard structure:
    [{content, source, score}, ...]
    """
    _ensure_demo_seed()

    driver = _driver()
    try:
        q = (query or "").strip()
        if not q:
            return []

        with driver.session() as session:
            records = session.run(
                """
                MATCH (a:Company {demo:true})
                WHERE toLower(a.name) CONTAINS toLower($q)
                   OR toLower(a.ticker) CONTAINS toLower($q)
                OPTIONAL MATCH (a)-[r]->(b:Company {demo:true})
                RETURN a.name AS a_name, a.ticker AS a_ticker,
                       type(r) AS rel_type, r.product AS rel_product, r.domain AS rel_domain,
                       b.name AS b_name, b.ticker AS b_ticker
                LIMIT $limit
                """,
                q=q,
                limit=max_results,
            )

            results: List[Dict[str, Any]] = []
            for rec in records:
                a_name = rec.get("a_name")
                a_ticker = rec.get("a_ticker")
                rel_type = rec.get("rel_type")
                b_name = rec.get("b_name")
                b_ticker = rec.get("b_ticker")

                if rel_type and b_name:
                    extra = rec.get("rel_product") or rec.get("rel_domain") or ""
                    extra_txt = f" ({extra})" if extra else ""
                    content = f"{a_name} ({a_ticker}) -[{rel_type}]{extra_txt}-> {b_name} ({b_ticker})"
                    score = 0.85
                else:
                    content = f"Company: {a_name} ({a_ticker})"
                    score = 0.75

                results.append(
                    {
                        "content": content,
                        "source": "neo4j:demo",
                        "score": float(score),
                    }
                )

            return results
    finally:
        driver.close()

