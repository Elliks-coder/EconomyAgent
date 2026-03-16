from __future__ import annotations

import argparse
import datetime as dt
import json
import re
from pathlib import Path
from typing import List

from app.ingest.entities.company_registry import load_company_registry_from_json
from app.ingest.pipelines.a_share_announcements_ingest import (
    ingest_a_share_announcements_for_date,
)
from app.ingest.pipelines.cninfo_disclosure_ingest import ingest_cninfo_disclosures
from app.ingest.pipelines.neo4j_backfill_from_qdrant import backfill_neo4j_from_qdrant
from app.ingest.pipelines.neo4j_relation_extract_from_qdrant import (
    extract_relations_to_neo4j_from_qdrant,
)
from app.ingest.pipelines.qdrant_backfill_bm25 import backfill_qdrant_bm25
import app.ingest.stores.neo4j_store as neo4j_store


def _parse_date(value: str) -> dt.date:
    return dt.date.fromisoformat((value or "").strip())


def _load_stock_codes_from_json(path: str | Path) -> List[str]:
    p = Path(path)
    obj = json.loads(p.read_text(encoding="utf-8"))
    items = obj.get("items") if isinstance(obj, dict) else obj
    if not isinstance(items, list):
        raise ValueError("Invalid stock list JSON: expected {'items': [...]} or a list")

    out: list[str] = []
    for it in items:
        if not isinstance(it, dict):
            continue
        code = str(it.get("code") or "").strip()
        if not code:
            continue
        out.append(code)
    return out


def _load_company_items_from_json(path: str | Path) -> list[dict]:
    """
    Loads a flexible company list JSON and returns raw dict items.
    Accepts:
    - {"items": [{...}, ...]}
    - [{...}, ...]
    """
    p = Path(path)
    obj = json.loads(p.read_text(encoding="utf-8"))
    items = obj.get("items") if isinstance(obj, dict) else obj
    if not isinstance(items, list):
        raise ValueError("Invalid company list JSON: expected {'items': [...]} or a list")
    out: list[dict] = []
    for it in items:
        if isinstance(it, dict):
            out.append(it)
    return out


_A_SHARE_CODE_RE = re.compile(r"^\d{6}$")


def _is_plausible_a_share_code(code: str) -> bool:
    code = str(code or "").strip()
    return bool(_A_SHARE_CODE_RE.match(code)) and code[0] in {"0", "3", "6", "8"}


def _filter_a_share_codes(codes: List[str]) -> List[str]:
    return [c for c in (codes or []) if _is_plausible_a_share_code(c)]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="economyagent-ingest")
    sub = p.add_subparsers(dest="command", required=True)

    repo_root = Path(__file__).resolve().parents[3]

    ann = sub.add_parser("announcements", help="Ingest A-share announcements (Eastmoney)")
    ann.add_argument("--date", type=_parse_date, required=True, help="YYYY-MM-DD")
    ann.add_argument(
        "--stocks-file",
        type=str,
        default=str(repo_root / "top50_a_share.json"),
        help="Path to top50 A-share JSON list",
    )
    ann.add_argument(
        "--categories",
        type=str,
        default="财务报告,重大事项",
        help="Comma-separated category groups (e.g. 财务报告,重大事项)",
    )
    ann.add_argument("--max-items", type=int, default=100, help="Max notices per day")
    ann.add_argument("--skip-pdf", action="store_true", help="Skip PDF download/parse/table storage")

    cn = sub.add_parser("cninfo", help="Ingest CNINFO disclosures (official) for coldstart")
    cn.add_argument("--start-date", type=_parse_date, required=True, help="YYYY-MM-DD")
    cn.add_argument("--end-date", type=_parse_date, required=True, help="YYYY-MM-DD")
    cn.add_argument(
        "--stocks-file",
        type=str,
        default=str(repo_root / "top50_tech_a_share.json"),
        help="Path to tech top50 A-share JSON list",
    )
    cn.add_argument("--per-company", type=int, default=20, help="Max disclosures per company")
    cn.add_argument("--global-max", type=int, default=800, help="Max disclosures overall")
    cn.add_argument("--byd-limit", type=int, default=200, help="Special cap for BYD (002594)")
    cn.add_argument("--max-pages", type=int, default=20, help="Max pages to fetch per company")
    cn.add_argument("--skip-pdf", action="store_true", help="Skip PDF download/parse (ingest titles only)")

    gs = sub.add_parser("graph-seed-tech", help="Seed tech company nodes into Neo4j (idempotent)")
    gs.add_argument(
        "--companies-file",
        type=str,
        default=str(repo_root / "top50_tech_a_share.json"),
        help="Path to Top50 tech companies JSON list",
    )

    bf = sub.add_parser(
        "graph-backfill-qdrant",
        help="Backfill Neo4j Event timeline from existing Qdrant docs (idempotent)",
    )
    bf.add_argument("--max-docs", type=int, default=5000, help="Max unique docs to backfill")
    bf.add_argument(
        "--sources",
        type=str,
        default="",
        help="Optional comma-separated sources filter (e.g. cninfo,eastmoney)",
    )

    relex = sub.add_parser(
        "graph-extract-relations-qdrant",
        help="Extract entity relations from Qdrant chunks into Neo4j (LLM, idempotent)",
    )
    relex.add_argument("--max-points", type=int, default=2000, help="Max Qdrant points to scan")
    relex.add_argument(
        "--sources",
        type=str,
        default="",
        help="Optional comma-separated sources filter (e.g. cninfo,eastmoney)",
    )
    relex.add_argument(
        "--min-confidence",
        type=float,
        default=0.6,
        help="Minimum confidence threshold for ingesting relations",
    )
    relex.add_argument(
        "--model",
        type=str,
        default="",
        help="Override relation extraction model (default: REL_EXTRACT_MODEL)",
    )
    relex.add_argument(
        "--workers",
        type=int,
        default=4,
        help="LLM concurrency (threads). Set to 1 to disable concurrency.",
    )
    relex.add_argument(
        "--llm-timeout-s",
        type=float,
        default=90.0,
        help="Per LLM request timeout in seconds (use 0 to disable).",
    )
    relex.add_argument(
        "--max-llm-calls",
        type=int,
        default=0,
        help="Hard cap for LLM calls (0 = unlimited).",
    )
    relex.add_argument(
        "--max-chunks-per-doc",
        type=int,
        default=2,
        help="Cap LLM calls per doc_id to control runtime/cost (0 = unlimited).",
    )
    relex.add_argument(
        "--verbose",
        action="store_true",
        help="Print progress logs to stderr.",
    )

    qbm25 = sub.add_parser(
        "qdrant-backfill-bm25",
        help="Backfill a hybrid Qdrant collection by copying dense vectors and computing BM25 sparse vectors",
    )
    qbm25.add_argument("--src", type=str, required=True, help="Source collection (dense-only or hybrid)")
    qbm25.add_argument("--dst", type=str, required=True, help="Destination collection (hybrid)")
    qbm25.add_argument("--batch-size", type=int, default=128, help="Scroll batch size")
    qbm25.add_argument("--limit", type=int, default=0, help="Max points to process (0 = unlimited)")
    return p


def main(argv: List[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "announcements":
        categories = [c.strip() for c in str(args.categories).split(",") if c.strip()]
        stocks_file = Path(args.stocks_file)
        stock_codes = _filter_a_share_codes(_load_stock_codes_from_json(stocks_file))
        registry = load_company_registry_from_json(stocks_file)

        stats = ingest_a_share_announcements_for_date(
            date=args.date,
            stock_codes=stock_codes,
            categories=categories,
            max_items=int(args.max_items),
            skip_pdf=bool(args.skip_pdf),
            company_registry=registry,
        )
        print(json.dumps(stats, ensure_ascii=False, indent=2))
        return 0

    if args.command == "cninfo":
        stocks_file = Path(args.stocks_file)
        stock_codes = _filter_a_share_codes(_load_stock_codes_from_json(stocks_file))
        registry = load_company_registry_from_json(stocks_file)

        special_limits = {"002594": int(args.byd_limit)} if int(args.byd_limit) > 0 else {}

        stats = ingest_cninfo_disclosures(
            start_date=args.start_date,
            end_date=args.end_date,
            stock_codes=stock_codes,
            per_company_limit=int(args.per_company),
            global_limit=int(args.global_max),
            special_limits=special_limits,
            skip_pdf=bool(args.skip_pdf),
            max_pages_per_company=int(args.max_pages),
            company_registry=registry,
        )
        print(json.dumps(stats, ensure_ascii=False, indent=2))
        return 0

    if args.command == "graph-seed-tech":
        companies_file = Path(args.companies_file)
        items = _load_company_items_from_json(companies_file)

        neo4j_store.ensure_schema()

        stats = {"seeded_companies": 0, "skipped_empty": 0}
        for it in items:
            name = str(it.get("name") or "").strip()
            code = str(it.get("code") or "").strip() or None
            if not name:
                stats["skipped_empty"] += 1
                continue
            neo4j_store.upsert_company(
                name=name,
                code=code,
                tags=["tech_top50"],
                props={"seed_list": "top50_tech_a_share"},
            )
            stats["seeded_companies"] += 1

        print(json.dumps(stats, ensure_ascii=False, indent=2))
        return 0

    if args.command == "graph-backfill-qdrant":
        sources = [s.strip() for s in str(args.sources or "").split(",") if s.strip()] or None
        stats = backfill_neo4j_from_qdrant(max_docs=int(args.max_docs), sources=sources)
        print(json.dumps(stats, ensure_ascii=False, indent=2))
        return 0

    if args.command == "graph-extract-relations-qdrant":
        sources = [s.strip() for s in str(args.sources or "").split(",") if s.strip()] or None
        model = str(args.model or "").strip() or None
        llm_timeout_s = float(args.llm_timeout_s) if float(args.llm_timeout_s or 0) > 0 else None
        stats = extract_relations_to_neo4j_from_qdrant(
            max_points=int(args.max_points),
            sources=sources,
            min_confidence=float(args.min_confidence),
            model=model,
            llm_workers=int(args.workers),
            llm_timeout_s=llm_timeout_s,
            max_llm_calls=int(args.max_llm_calls),
            max_chunks_per_doc=int(args.max_chunks_per_doc),
            verbose=bool(args.verbose),
        )
        print(json.dumps(stats, ensure_ascii=False, indent=2))
        return 0

    if args.command == "qdrant-backfill-bm25":
        stats = backfill_qdrant_bm25(
            src_collection=str(args.src),
            dst_collection=str(args.dst),
            batch_size=int(args.batch_size),
            limit=int(args.limit),
        )
        print(json.dumps(stats, ensure_ascii=False, indent=2))
        return 0

    raise ValueError(f"Unknown command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
