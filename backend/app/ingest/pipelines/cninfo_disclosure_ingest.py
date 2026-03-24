from __future__ import annotations

import datetime as dt
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import requests

from app.ingest.chunking.markdown_h2_chunker import chunk_markdown_h2
from app.ingest.entities.company_registry import CompanyRegistry
from app.ingest.entities.extract import extract_entities
from app.ingest.parsers.pdf_docling import convert_pdf_to_markdown_and_tables
from app.ingest.parsers.table_describe import describe_table
from app.ingest.parsers.table_serialization import (
    matrix_to_markdown,
    table_item_to_matrix,
    table_matrix_to_json,
)
from app.ingest.sources.cninfo_disclosure import CninfoDisclosureItem
from app.ingest.sources.cninfo_disclosure import fetch_his_announcements
from app.ingest.stores.postgres_tables import ensure_schema, insert_table
from app.ingest.stores.qdrant_store import doc_has_chunk_kind, upsert_text_chunks


# Heuristic title scoring to prioritize "strategic" disclosures for coldstart.
# This is intentionally lightweight and deterministic.
_POSITIVE_KEYWORDS: list[tuple[str, int]] = [
    ("战略合作", 12),
    ("合作协议", 9),
    ("战略", 8),
    ("对外投资", 10),
    ("投资", 6),
    ("重大投资", 10),
    ("项目", 4),
    ("募投", 8),
    ("募投项目", 10),
    ("签署", 4),
    ("协议", 3),
    ("董事会", 6),
    ("股东大会", 5),
    ("决议", 5),
    ("收购", 8),
    ("出售", 4),
    ("增资", 5),
    ("回购", 5),
    ("子公司", 4),
    ("成立", 3),
    ("产能", 5),
    ("基地", 4),
    ("工厂", 4),
    ("研发", 3),
]

_NEGATIVE_KEYWORDS: list[tuple[str, int]] = [
    ("证券变动月报表", -20),
    ("月报表", -12),
    ("产销快报", -2),
]


def score_disclosure_title(title: str) -> int:
    """
    Returns an integer score for ranking disclosure titles.
    Higher score means "more strategic / more likely useful for demo analysis".
    """
    t = "" if title is None else str(title)
    score = 0
    for k, w in _POSITIVE_KEYWORDS:
        if k and k in t:
            score += int(w)
    for k, w in _NEGATIVE_KEYWORDS:
        if k and k in t:
            score += int(w)
    return int(score)


def _sort_key(it: CninfoDisclosureItem) -> Tuple[int, dt.datetime]:
    return (score_disclosure_title(it.title), it.announcement_time)


def select_coldstart_disclosures(
    items: Iterable[CninfoDisclosureItem],
    *,
    per_company_limit: int = 20,
    global_limit: int = 800,
    special_limits: Optional[Dict[str, int]] = None,
) -> List[CninfoDisclosureItem]:
    """
    Select disclosures for coldstart ingestion.

    Rules:
    - cap each company by `per_company_limit`
    - override caps for certain companies via `special_limits` (e.g. BYD 002594 -> 200)
    - then apply `global_limit`
    - within caps: prioritize strategic titles (keyword scoring) and recency
    """
    special_limits = dict(special_limits or {})
    special_codes = set(special_limits.keys())

    by_code: dict[str, list[CninfoDisclosureItem]] = defaultdict(list)
    for it in items:
        if not it or not it.announcement_id:
            continue
        by_code[str(it.stock_code)].append(it)

    per_company_selected: list[CninfoDisclosureItem] = []
    for code, rows in by_code.items():
        cap = int(special_limits.get(code, per_company_limit) or 0)
        if cap <= 0:
            continue
        rows_sorted = sorted(rows, key=_sort_key, reverse=True)
        per_company_selected.extend(rows_sorted[:cap])

    # Deduplicate by announcement_id, keep best-scored one (should be unique anyway).
    best_by_id: dict[str, CninfoDisclosureItem] = {}
    for it in per_company_selected:
        prev = best_by_id.get(it.announcement_id)
        if not prev or _sort_key(it) > _sort_key(prev):
            best_by_id[it.announcement_id] = it
    per_company_selected = list(best_by_id.values())

    # Apply global cap, always preferring "special" companies first (demo focus).
    if global_limit and int(global_limit) > 0:
        cap = int(global_limit)
        if len(per_company_selected) > cap:
            special_rows = [it for it in per_company_selected if it.stock_code in special_codes]
            other_rows = [it for it in per_company_selected if it.stock_code not in special_codes]
            special_rows.sort(key=_sort_key, reverse=True)
            other_rows.sort(key=_sort_key, reverse=True)
            per_company_selected = (special_rows + other_rows)[:cap]

    per_company_selected.sort(key=_sort_key, reverse=True)
    return per_company_selected


def download_cninfo_pdf(
    url: str,
    *,
    dest: Path,
    timeout_s: int = 60,
    session: Optional[requests.Session] = None,
) -> Path:
    """
    Download a CNINFO PDF attachment from static.cninfo.com.cn.
    """
    if not url:
        raise ValueError("pdf url is required")

    sess = session or requests.Session()
    dest.parent.mkdir(parents=True, exist_ok=True)

    r = sess.get(url, timeout=timeout_s, headers={"User-Agent": "Mozilla/5.0"})
    r.raise_for_status()
    b = r.content or b""
    if not b.startswith(b"%PDF-"):
        raise ValueError("downloaded content is not a valid PDF")
    dest.write_bytes(b)
    return dest


def ingest_cninfo_disclosures(
    *,
    start_date: dt.date,
    end_date: dt.date,
    stock_codes: List[str],
    per_company_limit: int = 20,
    global_limit: int = 800,
    special_limits: Optional[Dict[str, int]] = None,
    skip_pdf: bool = False,
    max_pages_per_company: int = 20,
    company_registry: Optional[CompanyRegistry] = None,
    data_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Coldstart ingestion for CNINFO disclosures (巨潮资讯官方披露).
    """
    stats: Dict[str, Any] = {
        "selected_notices": 0,
        "skipped_existing": 0,
        "ingested_docs": 0,
        "errors": 0,
        "table_rows": 0,
        "error_samples": [],
    }

    def record_error(stage: str, exc: Exception, *, doc_id: str | None = None, stock_code: str | None = None) -> None:
        stats["errors"] += 1
        samples: list[str] = stats.get("error_samples") or []
        if len(samples) >= 10:
            stats["error_samples"] = samples
            return
        parts: list[str] = [f"stage={stage}"]
        if doc_id:
            parts.append(f"doc_id={doc_id}")
        if stock_code:
            parts.append(f"stock_code={stock_code}")
        parts.append(f"error={type(exc).__name__}: {exc}")
        samples.append(" ".join(parts))
        stats["error_samples"] = samples

    company_registry = company_registry or CompanyRegistry()
    data_dir = data_dir or (Path(__file__).resolve().parents[3] / "data")
    pdf_dir = data_dir / "pdfs_cninfo"

    sess = requests.Session()

    all_items: list[CninfoDisclosureItem] = []
    for code in stock_codes:
        code = str(code or "").strip()
        if not code:
            continue
        try:
            all_items.extend(
                fetch_his_announcements(
                    stock_code=code,
                    start_date=start_date,
                    end_date=end_date,
                    session=sess,
                    page_size=30,
                    max_pages=int(max_pages_per_company) if max_pages_per_company else None,
                )
            )
        except Exception as e:
            record_error("his_query", e, stock_code=code)

    selected = select_coldstart_disclosures(
        all_items,
        per_company_limit=int(per_company_limit),
        global_limit=int(global_limit),
        special_limits=dict(special_limits or {}),
    )
    stats["selected_notices"] = len(selected)

    for it in selected:
        doc_id = f"cninfo:{it.announcement_id}"

        wants_pdf = (not skip_pdf) and bool(it.pdf_url)
        if wants_pdf:
            # Allow upgrading title-only docs into full PDF markdown without re-embedding
            # when the PDF chunks are already present.
            if doc_has_chunk_kind(doc_id, "pdf_markdown"):
                stats["skipped_existing"] += 1
                continue
        else:
            # Title-only ingestion path (either --skip-pdf or missing attachment).
            if doc_has_chunk_kind(doc_id, "title"):
                stats["skipped_existing"] += 1
                continue

        payload_common = {
            "doc_type": "cninfo_disclosure",
            "source": "cninfo",
            "source_url": it.detail_url,
            "pdf_url": it.pdf_url,
            "notice_date": it.notice_date.isoformat(),
            "notice_title": it.title,
            "stock_code": it.stock_code,
            "stock_name": it.stock_name,
            "org_id": it.org_id,
        }

        try:
            if skip_pdf or not it.pdf_url:
                chunk_text = str(it.title or "").strip()
                if chunk_text:
                    ent = extract_entities(chunk_text, registry=company_registry)
                    upsert_text_chunks(
                        doc_id=doc_id,
                        title=it.title,
                        chunks=[chunk_text],
                        chunk_metadatas=[
                            {
                                "chunk_kind": "title",
                                "chunk_index": 0,
                                "company_nodes": [it.stock_code],
                                **ent,
                            }
                        ],
                        payload_common=payload_common,
                    )
                stats["ingested_docs"] += 1
                continue

            pdf_path = pdf_dir / f"{it.announcement_id}.pdf"
            if not pdf_path.exists():
                download_cninfo_pdf(it.pdf_url, dest=pdf_path, session=sess)

            md, tables = convert_pdf_to_markdown_and_tables(pdf_path)
            md_chunks = chunk_markdown_h2(md, max_tokens=600, overlap_tokens=100)
            if md_chunks:
                metas: list[dict[str, Any]] = []
                chunks_out: list[str] = []
                for idx, ch in enumerate(md_chunks):
                    # Prefix title so embeddings capture the announcement topic.
                    ch_txt = f"{it.title}\n\n{ch}".strip()
                    chunks_out.append(ch_txt)
                    ent = extract_entities(ch_txt, registry=company_registry)
                    company_nodes = [it.stock_code] + [
                        c for c in (ent.get("company_codes") or []) if c != it.stock_code
                    ]
                    metas.append(
                        {
                            "chunk_kind": "pdf_markdown",
                            "chunk_index": idx,
                            "company_nodes": company_nodes,
                            **ent,
                        }
                    )
                upsert_text_chunks(
                    doc_id=doc_id,
                    title=it.title,
                    chunks=chunks_out,
                    chunk_metadatas=metas,
                    payload_common=payload_common,
                )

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
                    source="cninfo",
                    source_url=it.detail_url,
                    stock_code=it.stock_code,
                    stock_name=it.stock_name,
                    notice_date=it.notice_date.isoformat(),
                    table_index=t_idx,
                    table_markdown=table_md,
                    table_json=table_json,
                )
                desc = describe_table(matrix)
                upsert_text_chunks(
                    doc_id=doc_id,
                    title=f"{it.title} (Table {t_idx})",
                    chunks=[desc],
                    chunk_metadatas=[
                        {
                            "chunk_kind": "table_desc",
                            "chunk_index": t_idx,
                            "table_id": table_id,
                            "table_index": t_idx,
                            "company_nodes": [it.stock_code],
                        }
                    ],
                    payload_common=payload_common,
                )
                stats["table_rows"] += 1

            stats["ingested_docs"] += 1
        except Exception as e:
            record_error("ingest", e, doc_id=doc_id, stock_code=it.stock_code)

    return stats
