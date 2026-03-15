from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests

from app.ingest.chunking.markdown_h2_chunker import chunk_markdown_h2
from app.ingest.chunking.news_chunker import chunk_news
from app.ingest.entities.company_registry import CompanyRegistry
from app.ingest.entities.extract import extract_entities
from app.ingest.parsers.pdf_docling import convert_pdf_to_markdown_and_tables
from app.ingest.parsers.table_describe import describe_table
from app.ingest.parsers.table_serialization import (
    matrix_to_markdown,
    table_item_to_matrix,
    table_matrix_to_json,
)
from app.ingest.pipelines.announcements import select_notices
from app.ingest.sources.eastmoney_announcements import (
    NoticeListItem,
    fetch_notice_detail,
    fetch_notice_list,
)
from app.ingest.sources.pdf_download import download_pdf
from app.ingest.stores.postgres_tables import ensure_schema, insert_table
from app.ingest.stores.qdrant_store import doc_has_chunk_kind, upsert_text_chunks


def _detail_page_url(stock_code: str, art_code: str) -> str:
    return f"https://data.eastmoney.com/notices/detail/{stock_code}/{art_code}.html"


def _looks_like_pdf(path: Path) -> bool:
    try:
        with open(path, "rb") as f:
            return f.read(5) == b"%PDF-"
    except Exception:
        return False


def ingest_a_share_announcements_for_date(
    *,
    date: dt.date,
    stock_codes: List[str],
    categories: List[str],
    max_items: int = 100,
    skip_pdf: bool = False,
    company_registry: Optional[CompanyRegistry] = None,
    data_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Ingest A-share announcements for the given date into Qdrant, with optional PDF parsing.
    """
    stats: Dict[str, Any] = {
        "selected_notices": 0,
        "skipped_existing": 0,
        "ingested_docs": 0,
        "errors": 0,
        "table_rows": 0,
        # Keep a small sample of errors to make CLI runs debuggable without digging logs.
        "error_samples": [],
    }

    def record_error(stage: str, exc: Exception, *, doc_id: str | None = None, item: NoticeListItem | None = None) -> None:
        stats["errors"] += 1
        samples: list[str] = stats.get("error_samples") or []
        if len(samples) >= 10:
            stats["error_samples"] = samples
            return

        parts: list[str] = [f"stage={stage}"]
        if doc_id:
            parts.append(f"doc_id={doc_id}")
        if item is not None:
            if getattr(item, "stock_code", None):
                parts.append(f"stock_code={item.stock_code}")
            if getattr(item, "category_group", None):
                parts.append(f"category_group={item.category_group}")
        parts.append(f"error={type(exc).__name__}: {exc}")
        samples.append(" ".join(parts))
        stats["error_samples"] = samples

    company_registry = company_registry or CompanyRegistry()
    data_dir = data_dir or (Path(__file__).resolve().parents[3] / "data")
    pdf_dir = data_dir / "pdfs"

    sess = requests.Session()

    all_items: list[NoticeListItem] = []
    for code in stock_codes:
        for cat in categories:
            try:
                all_items.extend(
                    fetch_notice_list(stock_code=code, date=date, category_group=cat, session=sess)
                )
            except Exception as e:
                # Listing failures should not stop the whole run.
                record_error("notice_list", e, doc_id=None, item=None)

    selected = select_notices(all_items, max_items=max_items)
    stats["selected_notices"] = len(selected)

    for item in selected:
        doc_id = item.art_code
        has_notice = doc_has_chunk_kind(doc_id, "notice_content")
        has_pdf = doc_has_chunk_kind(doc_id, "pdf_markdown")

        if skip_pdf and has_notice:
            stats["skipped_existing"] += 1
            continue
        # Fast skip for fully ingested docs when we expect both text + PDF chunks.
        if (not skip_pdf) and has_notice and has_pdf:
            stats["skipped_existing"] += 1
            continue

        try:
            detail = fetch_notice_detail(art_code=doc_id, session=sess)
        except Exception as e:
            record_error("notice_detail", e, doc_id=doc_id, item=item)
            continue

        wants_pdf = (not skip_pdf) and bool(detail.pdf_url)
        if has_notice and (not wants_pdf or has_pdf):
            stats["skipped_existing"] += 1
            continue

        payload_common = {
            "doc_type": "announcement",
            "source": "eastmoney",
            "source_url": _detail_page_url(item.stock_code, doc_id),
            "pdf_url": detail.pdf_url,
            "notice_date": detail.notice_date.isoformat(),
            "notice_title": detail.notice_title,
            "category_group": item.category_group,
            "column_name": item.column_name,
            "stock_code": item.stock_code,
            "stock_name": item.stock_name,
        }

        did_upsert = False

        # 1) Notice plain text -> paragraph chunking -> token windows (idempotent per chunk_kind)
        if not has_notice:
            try:
                text_chunks = chunk_news(detail.notice_content, max_tokens=600, overlap_tokens=100)
                metas = []
                for i, ch in enumerate(text_chunks):
                    ent = extract_entities(ch, registry=company_registry)
                    company_nodes = [item.stock_code] + [
                        c for c in (ent.get("company_codes") or []) if c != item.stock_code
                    ]
                    metas.append(
                        {
                            "chunk_kind": "notice_content",
                            "chunk_index": i,
                            "company_nodes": company_nodes,
                            **ent,
                        }
                    )

                if text_chunks:
                    upsert_text_chunks(
                        doc_id=doc_id,
                        title=detail.notice_title,
                        chunks=text_chunks,
                        chunk_metadatas=metas,
                        payload_common=payload_common,
                    )
                    did_upsert = True
            except Exception as e:
                record_error("notice_content_upsert", e, doc_id=doc_id, item=item)

        # 2) PDF path (optional, best-effort)
        if wants_pdf and (not has_pdf):
            try:
                pdf_path = pdf_dir / f"{doc_id}.pdf"
                if pdf_path.exists() and not _looks_like_pdf(pdf_path):
                    # Stale/blocked downloads can leave HTML/JS with .pdf suffix.
                    try:
                        pdf_path.unlink()
                    except Exception:
                        pass

                if not pdf_path.exists():
                    download_pdf(detail.pdf_url, dest=pdf_path, session=sess)

                md, tables = convert_pdf_to_markdown_and_tables(pdf_path)
                md_chunks = chunk_markdown_h2(md, max_tokens=600, overlap_tokens=100)
                if md_chunks:
                    md_metas = []
                    for i, ch in enumerate(md_chunks):
                        ent = extract_entities(ch, registry=company_registry)
                        company_nodes = [item.stock_code] + [
                            c for c in (ent.get("company_codes") or []) if c != item.stock_code
                        ]
                        md_metas.append(
                            {
                                "chunk_kind": "pdf_markdown",
                                "chunk_index": i,
                                "company_nodes": company_nodes,
                                **ent,
                            }
                        )
                    upsert_text_chunks(
                        doc_id=doc_id,
                        title=detail.notice_title,
                        chunks=md_chunks,
                        chunk_metadatas=md_metas,
                        payload_common=payload_common,
                    )
                    did_upsert = True

                if tables:
                    ensure_schema()

                for t_idx, table in enumerate(tables or []):
                    matrix = table_item_to_matrix(table)
                    if not matrix:
                        continue
                    table_md = matrix_to_markdown(matrix)
                    table_json = table_matrix_to_json(matrix)
                    table_id = insert_table(
                        doc_id=doc_id,
                        source="eastmoney",
                        source_url=payload_common["source_url"],
                        stock_code=item.stock_code,
                        stock_name=item.stock_name,
                        notice_date=detail.notice_date.isoformat(),
                        table_index=t_idx,
                        table_markdown=table_md,
                        table_json=table_json,
                    )

                    desc = describe_table(matrix)
                    upsert_text_chunks(
                        doc_id=doc_id,
                        title=f"{detail.notice_title} (Table {t_idx})",
                        chunks=[desc],
                        chunk_metadatas=[
                            {
                                "chunk_kind": "table_desc",
                                "chunk_index": t_idx,
                                "table_id": table_id,
                                "table_index": t_idx,
                                "company_nodes": [item.stock_code],
                            }
                        ],
                        payload_common=payload_common,
                    )
                    stats["table_rows"] += 1
                    did_upsert = True
            except Exception as e:
                # Best-effort: keep the ingested notice text even if PDF fails.
                record_error("pdf_ingest", e, doc_id=doc_id, item=item)

        if did_upsert:
            stats["ingested_docs"] += 1
    return stats
