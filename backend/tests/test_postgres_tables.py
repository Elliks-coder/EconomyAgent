import importlib
import os
import uuid


def test_postgres_table_store_can_insert_and_fetch():
    os.environ["POSTGRES_DSN"] = os.environ.get(
        "POSTGRES_DSN",
        "postgresql://economyagent:economyagent@localhost:5434/economyagent",
    )

    import app.core.config as config
    import app.ingest.stores.postgres_tables as pg_tables  # noqa: F401

    importlib.reload(config)
    importlib.reload(pg_tables)

    pg_tables.ensure_schema()

    table_id = pg_tables.insert_table(
        doc_id=f"AN_TEST_{uuid.uuid4().hex[:8]}",
        source="eastmoney",
        source_url="https://data.eastmoney.com/notices/detail/688584/AN_TEST.html",
        stock_code="688584",
        stock_name="上海合晶",
        notice_date="2026-03-14",
        table_index=0,
        table_markdown="|A|B|\n|---|---|\n|1|2|",
        table_json={"rows": [["A", "B"], ["1", "2"]]},
    )
    assert table_id

    row = pg_tables.get_table(table_id)
    assert row is not None
    assert row["table_id"] == table_id
    assert row["stock_code"] == "688584"
    assert "table_markdown" in row and row["table_markdown"].startswith("|A|B|")

