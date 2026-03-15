from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path
from typing import List

from app.ingest.entities.company_registry import load_company_registry_from_json
from app.ingest.pipelines.a_share_announcements_ingest import (
    ingest_a_share_announcements_for_date,
)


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
    return p


def main(argv: List[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "announcements":
        categories = [c.strip() for c in str(args.categories).split(",") if c.strip()]
        stocks_file = Path(args.stocks_file)
        stock_codes = _load_stock_codes_from_json(stocks_file)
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

    raise ValueError(f"Unknown command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
