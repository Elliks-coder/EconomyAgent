from __future__ import annotations

import uuid
from typing import Any, Dict, Optional

import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Json

from app.core.config import settings


def _connect() -> psycopg.Connection:
    return psycopg.connect(settings.POSTGRES_DSN, row_factory=dict_row)


def ensure_schema() -> None:
    """
    Creates the minimal table storage schema for PDF tables (idempotent).
    """
    ddl = """
    CREATE TABLE IF NOT EXISTS ingested_tables (
      table_id UUID PRIMARY KEY,
      doc_id TEXT NOT NULL,
      source TEXT NOT NULL,
      source_url TEXT NOT NULL,
      stock_code TEXT,
      stock_name TEXT,
      notice_date DATE,
      table_index INTEGER NOT NULL,
      table_markdown TEXT NOT NULL,
      table_json JSONB NOT NULL,
      created_at TIMESTAMPTZ NOT NULL DEFAULT now()
    );
    CREATE INDEX IF NOT EXISTS idx_ingested_tables_doc_id ON ingested_tables (doc_id);
    CREATE INDEX IF NOT EXISTS idx_ingested_tables_stock_code ON ingested_tables (stock_code);
    """
    with _connect() as conn:
        conn.execute(ddl)


def insert_table(
    *,
    doc_id: str,
    source: str,
    source_url: str,
    stock_code: str | None,
    stock_name: str | None,
    notice_date: str | None,
    table_index: int,
    table_markdown: str,
    table_json: Dict[str, Any],
) -> str:
    """
    Inserts one extracted table record and returns the new table_id (UUID string).
    """
    table_uuid = uuid.uuid4()
    sql = """
    INSERT INTO ingested_tables (
      table_id, doc_id, source, source_url, stock_code, stock_name,
      notice_date, table_index, table_markdown, table_json
    ) VALUES (
      %(table_id)s, %(doc_id)s, %(source)s, %(source_url)s, %(stock_code)s, %(stock_name)s,
      %(notice_date)s, %(table_index)s, %(table_markdown)s, %(table_json)s
    )
    """
    params = {
        "table_id": table_uuid,
        "doc_id": str(doc_id),
        "source": str(source),
        "source_url": str(source_url),
        "stock_code": str(stock_code) if stock_code else None,
        "stock_name": str(stock_name) if stock_name else None,
        "notice_date": notice_date,
        "table_index": int(table_index),
        "table_markdown": str(table_markdown),
        "table_json": Json(table_json or {}),
    }
    with _connect() as conn:
        conn.execute(sql, params)
    return str(table_uuid)


def get_table(table_id: str) -> Optional[Dict[str, Any]]:
    sql = """
    SELECT
      table_id::text AS table_id,
      doc_id,
      source,
      source_url,
      stock_code,
      stock_name,
      notice_date::text AS notice_date,
      table_index,
      table_markdown,
      table_json,
      created_at::text AS created_at
    FROM ingested_tables
    WHERE table_id = %(table_id)s
    """
    with _connect() as conn:
        row = conn.execute(sql, {"table_id": uuid.UUID(str(table_id))}).fetchone()
        return dict(row) if row else None

