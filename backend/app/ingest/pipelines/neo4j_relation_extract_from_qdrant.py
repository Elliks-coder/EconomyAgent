from __future__ import annotations

import json
import re
import sys
import time
import uuid
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Set

from qdrant_client import QdrantClient
from qdrant_client.models import FieldCondition, Filter, MatchAny, MatchValue

from app.core.config import settings
from app.core.llm import get_llm
from app.ingest.entities.company_registry import CompanyRegistry
from app.ingest.entities.company_registry import load_company_registry_from_json
from app.ingest.stores import neo4j_store


_REL_UUID_NAMESPACE = uuid.UUID("00000000-0000-0000-0000-000000000002")

_SYMMETRIC_REL_TYPES = {"COMPETES_WITH", "COOPERATES_WITH"}

_RELATION_KEYWORDS = [
    # Cooperation/competition
    "合作",
    "战略合作",
    "签署",
    "协议",
    "竞争",
    "对标",
    "竞品",
    # Supply chain
    "供应",
    "供货",
    "采购",
    "客户",
    # Investment/M&A
    "投资",
    "入股",
    "收购",
    "增资",
    # Subsidiary / org
    "子公司",
    "控股",
    "全资",
    "附属公司",
    # People
    "董事长",
    "CEO",
    "总经理",
    "首席执行官",
    # Product / R&D
    "研发",
    "开发",
    "推出",
    "发布",
    "产品",
    # Industry
    "行业",
    "领域",
    "赛道",
]


def _qdrant_client() -> QdrantClient:
    return QdrantClient(url=settings.QDRANT_URL, api_key=settings.QDRANT_API_KEY)


def _build_scroll_filter(*, sources: Optional[List[str]]) -> Filter:
    must: list[Any] = []
    must_not: list[Any] = [FieldCondition(key="source", match=MatchValue(value="demo_seed"))]
    if sources:
        must.append(FieldCondition(key="source", match=MatchAny(any=[str(s) for s in sources])))
    return Filter(must=must or None, must_not=must_not or None)


def _iter_qdrant_points(
    *,
    client: QdrantClient,
    collection: str,
    sources: Optional[List[str]],
    max_points: int,
) -> Iterable[Dict[str, Any]]:
    """
    Yields Qdrant payload dicts (with a few point fields) via scroll.
    """
    offset = None
    batch_size = 256
    scroll_filter = _build_scroll_filter(sources=sources)
    yielded = 0

    while True:
        points, offset = client.scroll(
            collection_name=collection,
            scroll_filter=scroll_filter,
            limit=batch_size,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )
        for p in points or []:
            payload = dict(p.payload or {})
            payload["_point_id"] = str(getattr(p, "id", "") or "")
            yield payload
            yielded += 1
            if max_points and max_points > 0 and yielded >= int(max_points):
                return

        if offset is None:
            break


def _make_rel_key(
    *,
    doc_id: str,
    chunk_kind: str,
    chunk_index: int,
    rel_type: str,
    from_key: str,
    to_key: str,
    evidence: str,
) -> str:
    raw = f"{doc_id}|{chunk_kind}|{chunk_index}|{rel_type}|{from_key}|{to_key}|{evidence}"
    return str(uuid.uuid5(_REL_UUID_NAMESPACE, raw))


def _default_registry() -> CompanyRegistry:
    """
    Load the anchor company registry from both lists:
    - top50_tech_a_share.json (historical ingestion seed)
    - top50_tech_companies.json (the user's canonical Tech Top50 list)
    """
    repo_root = Path(__file__).resolve().parents[4]
    paths = [
        repo_root / "top50_tech_a_share.json",
        repo_root / "top50_tech_companies.json",
    ]
    merged_code_to_name: dict[str, str] = {}
    merged_name_to_code: dict[str, str] = {}
    for p in paths:
        if not p.exists():
            continue
        try:
            reg = load_company_registry_from_json(p)
            merged_code_to_name.update(reg.code_to_name or {})
            merged_name_to_code.update(reg.name_to_code or {})
        except Exception:
            continue
    return CompanyRegistry(code_to_name=merged_code_to_name, name_to_code=merged_name_to_code)


def _parse_json_object(text: str) -> dict[str, Any]:
    """
    Best-effort JSON object parser for LLM outputs.
    """
    t = (text or "").strip()
    if not t:
        return {}
    try:
        obj = json.loads(t)
        return obj if isinstance(obj, dict) else {}
    except Exception:
        # Try to salvage from fenced/code-formatted responses.
        m = re.search(r"\{.*\}", t, flags=re.DOTALL)
        if not m:
            return {}
        try:
            obj = json.loads(m.group(0))
            return obj if isinstance(obj, dict) else {}
        except Exception:
            return {}


def _should_call_llm(*, text: str, company_nodes: list[str]) -> bool:
    if len(set(company_nodes or [])) >= 2:
        return True
    t = (text or "").strip()
    if not t:
        return False
    return any(k in t for k in _RELATION_KEYWORDS)


def _extract_relations_with_llm(
    *,
    text: str,
    company_mentions: list[dict[str, str]],
    meta: dict[str, Any],
    model: str,
    timeout_s: float | None = None,
    max_completion_tokens: int | None = 512,
) -> list[dict[str, Any]]:
    """
    LLM-based relation extraction.
    Output contract: a list of relation dicts (see prompt).
    """
    prompt = (
        "你是信息抽取引擎。请只基于给定文本抽取事实关系，禁止推测。\n"
        "你必须输出严格的 JSON 对象，不要输出任何额外文字。\n"
        "\n"
        "允许的关系类型(type)如下（大小写不敏感）：\n"
        "- COMPETES_WITH: A 与 B 竞争（对称）\n"
        "- SUPPLIES_TO: A 向 B 供货（A->B）\n"
        "- INVESTS_IN: A 投资/入股/收购 B（A->B）\n"
        "- SUBSIDIARY_OF: A 是 B 的子公司/附属公司（A->B，子->母）\n"
        "- COOPERATES_WITH: A 与 B 合作/签署合作协议（对称）\n"
        "- LEADS: Person 领导/担任高管于 Company（Person->Company）\n"
        "- DEVELOPS: Company 开发/推出 Product（Company->Product）\n"
        "- BELONGS_TO: Company 属于 Industry（Company->Industry）\n"
        "\n"
        "抽取规则：\n"
        "1) 每条关系必须包含 evidence 字段，且 evidence 必须是原文的连续子串（完全一致）。\n"
        "2) 如果无法给出满足(1)的 evidence，则不要输出该关系。\n"
        "3) confidence 为 0-1 小数。\n"
        "\n"
        "实体格式：\n"
        "- Company: {\"entity_type\":\"Company\",\"code\":\"可选\",\"name\":\"必填\"}\n"
        "- Person/Product/Industry: {\"entity_type\":\"Person|Product|Industry\",\"name\":\"必填\"}\n"
        "\n"
        "你将收到：公司候选(company_mentions)列表（便于归一化）、文档元数据(meta)以及文本(text)。\n"
        "\n"
        "请输出 JSON：\n"
        "{\n"
        "  \"relations\": [\n"
        "    {\n"
        "      \"type\": \"COOPERATES_WITH\",\n"
        "      \"direction\": \"symmetric|forward\",\n"
        "      \"from\": { ... },\n"
        "      \"to\": { ... },\n"
        "      \"evidence\": \"...\",\n"
        "      \"confidence\": 0.8,\n"
        "      \"attributes\": { }\n"
        "    }\n"
        "  ]\n"
        "}\n"
    )

    from langchain_core.output_parsers import StrOutputParser
    from langchain_core.prompts import ChatPromptTemplate

    llm = get_llm(
        temperature=0.0,
        max_retries=2,
        model=model,
        timeout=timeout_s,
        max_completion_tokens=max_completion_tokens,
    )
    user_content = json.dumps(
        {
            "meta": meta,
            "company_mentions": company_mentions,
            "text": text,
        },
        ensure_ascii=False,
    )

    # NOTE: ChatPromptTemplate treats `{...}` as template variables; we pass the full
    # system prompt as a variable to avoid escaping the many JSON braces in it.
    tmpl = ChatPromptTemplate.from_messages([("system", "{system_prompt}"), ("user", "{payload}")])
    chain = tmpl | llm | StrOutputParser()
    raw = chain.invoke({"system_prompt": prompt, "payload": user_content})
    obj = _parse_json_object(str(raw))
    rels = obj.get("relations") if isinstance(obj, dict) else None
    if not isinstance(rels, list):
        return []
    out: list[dict[str, Any]] = []
    for it in rels:
        if isinstance(it, dict):
            out.append(it)
    return out


def _upsert_entity(
    ent: dict[str, Any],
    *,
    registry: CompanyRegistry,
    meta: dict[str, Any],
) -> tuple[str, str]:
    """
    Returns (neo4j_key, entity_type).
    """
    ent_type = str(ent.get("entity_type") or "").strip()
    if not ent_type:
        raise ValueError("entity_type is required")

    if ent_type == "Company":
        code = str(ent.get("code") or "").strip() or None
        name = str(ent.get("name") or "").strip()
        if not code and name:
            mapped = (registry.lookup_code(name) or "").strip()
            code = mapped or None
        if code and not name:
            name = registry.lookup_name(code) or code
        key = neo4j_store.upsert_company(name=name or (code or ""), code=code)
        return key, ent_type

    if ent_type == "Person":
        name = str(ent.get("name") or "").strip()
        key = neo4j_store.upsert_person(name=name)
        return key, ent_type

    if ent_type == "Product":
        name = str(ent.get("name") or "").strip()
        key = neo4j_store.upsert_product(name=name)
        return key, ent_type

    if ent_type == "Industry":
        name = str(ent.get("name") or "").strip()
        key = neo4j_store.upsert_industry(name=name)
        return key, ent_type

    raise ValueError(f"Unsupported entity_type: {ent_type}")


def extract_relations_to_neo4j_from_qdrant(
    *,
    max_points: int = 2_000,
    sources: Optional[List[str]] = None,
    min_confidence: float = 0.6,
    registry: Optional[CompanyRegistry] = None,
    anchor_codes: Optional[Set[str]] = None,
    model: Optional[str] = None,
    llm_workers: int = 1,
    llm_timeout_s: float | None = 90.0,
    max_llm_calls: int = 0,
    max_chunks_per_doc: int = 0,
    verbose: bool = False,
    extractor: Optional[
        Callable[[Any], List[Dict[str, Any]]]
        | Callable[..., List[Dict[str, Any]]]
    ] = None,
) -> Dict[str, Any]:
    """
    Extract entity relations from Qdrant chunks and write them to Neo4j as evidence-level edges.

    This pipeline is designed to be:
    - idempotent via deterministic relationship keys
    - testable by injecting a custom `extractor` (no external LLM required)
    """
    stats: Dict[str, Any] = {
        "scanned_points": 0,
        "processed_points": 0,
        "llm_calls": 0,
        "extracted_relations": 0,
        "ingested_relations": 0,
        "ingested_involved_in": 0,
        "skipped_unanchored": 0,
        "skipped_no_signal": 0,
        "skipped_llm_cap": 0,
        "skipped_chunk_cap": 0,
        "skipped_low_confidence": 0,
        "skipped_bad_evidence": 0,
        "errors": 0,
        "error_samples": [],
    }

    def record_error(stage: str, exc: Exception, *, doc_id: str | None = None) -> None:
        stats["errors"] += 1
        samples: list[str] = stats.get("error_samples") or []
        if len(samples) >= 10:
            stats["error_samples"] = samples
            return
        parts: list[str] = [f"stage={stage}"]
        if doc_id:
            parts.append(f"doc_id={doc_id}")
        parts.append(f"error={type(exc).__name__}: {exc}")
        samples.append(" ".join(parts))
        stats["error_samples"] = samples

    def log(msg: str) -> None:
        if not verbose:
            return
        ts = time.strftime("%H:%M:%S")
        print(f"[{ts}] {msg}", file=sys.stderr, flush=True)

    def ingest_relations_for_ctx(*, rels: list[dict[str, Any]], ctx: dict[str, Any]) -> None:
        """
        Ingest LLM-extracted relations for one chunk context into Neo4j.
        """
        text = str(ctx.get("text") or "")
        doc_id = str(ctx.get("doc_id") or "")
        chunk_kind = str(ctx.get("chunk_kind") or "")
        chunk_index = int(ctx.get("chunk_index") or 0)
        notice_date = str(ctx.get("notice_date") or "").strip()
        source_url = str(ctx.get("source_url") or "").strip()

        stats["processed_points"] += 1
        stats["extracted_relations"] += len(rels or [])

        for rel in rels or []:
            try:
                rel_type = str((rel or {}).get("type") or "").strip().upper()
                if not rel_type:
                    continue

                conf = float((rel or {}).get("confidence") or 0.0)
                if conf < float(min_confidence):
                    stats["skipped_low_confidence"] += 1
                    continue

                evidence = str((rel or {}).get("evidence") or "").strip()
                if not evidence or evidence not in text:
                    stats["skipped_bad_evidence"] += 1
                    continue

                from_ent = (rel or {}).get("from") or {}
                to_ent = (rel or {}).get("to") or {}

                from_key, from_type = _upsert_entity(from_ent, registry=registry, meta=dict(ctx.get("meta") or {}))
                to_key, to_type = _upsert_entity(to_ent, registry=registry, meta=dict(ctx.get("meta") or {}))

                # Keep only relations involving at least one anchor company.
                if not (
                    (from_type == "Company" and from_key in anchor_company_keys)
                    or (to_type == "Company" and to_key in anchor_company_keys)
                ):
                    stats["skipped_unanchored"] += 1
                    continue

                # Symmetric edges: canonicalize direction to avoid duplicates.
                if rel_type in _SYMMETRIC_REL_TYPES:
                    if to_key < from_key:
                        from_key, to_key = to_key, from_key

                rel_key = _make_rel_key(
                    doc_id=doc_id,
                    chunk_kind=chunk_kind,
                    chunk_index=chunk_index,
                    rel_type=rel_type,
                    from_key=from_key,
                    to_key=to_key,
                    evidence=evidence,
                )

                props = dict((rel or {}).get("attributes") or {})
                props.update(
                    {
                        "key": rel_key,
                        "doc_id": doc_id,
                        "chunk_kind": chunk_kind,
                        "chunk_index": chunk_index,
                        "notice_date": notice_date,
                        "source_url": source_url,
                        "evidence": evidence,
                        "confidence": conf,
                        "method": ctx.get("method") or "llm",
                        "symmetric": rel_type in _SYMMETRIC_REL_TYPES,
                        "from_entity_type": from_type,
                        "to_entity_type": to_type,
                    }
                )

                neo4j_store.merge_relation_with_key(
                    from_key=from_key,
                    rel_type=rel_type,
                    to_key=to_key,
                    rel_key=rel_key,
                    props=props,
                )
                stats["ingested_relations"] += 1
            except Exception as e:
                record_error("ingest_relation", e, doc_id=doc_id)

    registry = registry or _default_registry()
    anchor_codes = set(anchor_codes or (registry.code_to_name or {}).keys())
    anchor_names = set((registry.name_to_code or {}).keys()) | set((registry.code_to_name or {}).values())
    # For fast membership checks on evidence edges.
    anchor_company_keys = set()
    for c in anchor_codes:
        c = str(c or "").strip()
        if c:
            anchor_company_keys.add(f"code:{c}")
            name = registry.lookup_name(c)
            if name:
                anchor_company_keys.add(f"name:{name}")
    for n in anchor_names:
        n = str(n or "").strip()
        if n:
            anchor_company_keys.add(f"name:{n}")

    client = _qdrant_client()
    collection = settings.QDRANT_COLLECTION
    if not client.collection_exists(collection):
        return stats

    try:
        neo4j_store.ensure_schema()
    except Exception as e:
        record_error("ensure_schema", e)
        return stats

    extractor_fn = extractor
    model_name = str(model or settings.REL_EXTRACT_MODEL or settings.MODEL_NAME)

    llm_workers = int(llm_workers or 1)
    max_llm_calls = int(max_llm_calls or 0)
    max_chunks_per_doc = int(max_chunks_per_doc or 0)

    # Track per-doc INVOLVED_IN edges so we don't spam Neo4j with duplicate merges.
    involved_codes_by_doc: dict[str, set[str]] = {}

    # Track how many chunks we've sent to the LLM per doc to keep runtime/cost bounded.
    llm_chunks_by_doc: dict[str, int] = {}

    def _upsert_involved_in_edges(
        *,
        doc_id: str,
        title: str,
        notice_date: str,
        source: str,
        source_url: str,
        stock_code: str | None,
        stock_name: str | None,
        company_nodes: list[str],
    ) -> None:
        if title and source_url:
            neo4j_store.upsert_event(
                key=doc_id,
                title=title,
                notice_date=notice_date or None,
                source=source,
                source_url=source_url,
                props={"stock_code": stock_code or "", "stock_name": stock_name or ""},
            )

        seen = involved_codes_by_doc.setdefault(doc_id, set())

        if stock_code and stock_code not in seen:
            issuer_key = neo4j_store.upsert_company(
                name=stock_name or stock_code,
                code=stock_code,
                tags=["tech_top50"] if stock_code in anchor_codes else [],
            )
            rel_key = _make_rel_key(
                doc_id=doc_id,
                chunk_kind="event",
                chunk_index=0,
                rel_type="INVOLVED_IN",
                from_key=issuer_key,
                to_key=str(doc_id),
                evidence="issuer",
            )
            neo4j_store.merge_relation_with_key(
                from_key=issuer_key,
                rel_type="INVOLVED_IN",
                to_key=str(doc_id),
                rel_key=rel_key,
                props={
                    "key": rel_key,
                    "role": "issuer",
                    "doc_id": doc_id,
                    "source_url": source_url,
                    "notice_date": notice_date,
                },
            )
            stats["ingested_involved_in"] += 1
            seen.add(stock_code)

        for c in company_nodes or []:
            c = str(c or "").strip()
            if not c or (stock_code and c == stock_code) or c in seen:
                continue
            ck = neo4j_store.upsert_company(
                name=registry.lookup_name(c) or c,
                code=c,
                tags=["tech_top50"] if c in anchor_codes else ["mentioned"],
            )
            rel_key = _make_rel_key(
                doc_id=doc_id,
                chunk_kind="event",
                chunk_index=0,
                rel_type="INVOLVED_IN",
                from_key=ck,
                to_key=str(doc_id),
                evidence="mentioned",
            )
            neo4j_store.merge_relation_with_key(
                from_key=ck,
                rel_type="INVOLVED_IN",
                to_key=str(doc_id),
                rel_key=rel_key,
                props={
                    "key": rel_key,
                    "role": "mentioned",
                    "doc_id": doc_id,
                    "source_url": source_url,
                    "notice_date": notice_date,
                },
            )
            stats["ingested_involved_in"] += 1
            seen.add(c)

    def _maybe_skip_llm_for_doc(doc_id: str) -> bool:
        if max_chunks_per_doc <= 0:
            return False
        cur = int(llm_chunks_by_doc.get(doc_id, 0) or 0)
        if cur >= max_chunks_per_doc:
            return True
        llm_chunks_by_doc[doc_id] = cur + 1
        return False

    def _build_ctx(*, doc_id: str, text: str, chunk_kind: str, chunk_index: int, notice_date: str, source_url: str, meta: dict[str, Any], method: str) -> dict[str, Any]:
        return {
            "doc_id": doc_id,
            "text": text,
            "chunk_kind": chunk_kind,
            "chunk_index": chunk_index,
            "notice_date": notice_date,
            "source_url": source_url,
            "meta": meta,
            "method": method,
        }

    def _iter_points():
        return _iter_qdrant_points(
            client=client,
            collection=collection,
            sources=sources,
            max_points=int(max_points),
        )

    if extractor_fn is None and llm_workers > 1:
        pending: dict[Future, dict[str, Any]] = {}
        max_pending = max(int(llm_workers) * 2, 4)

        def drain_pending(*, block: bool) -> None:
            if not pending:
                return
            done, _ = wait(
                pending.keys(),
                timeout=None if block else 0,
                return_when=FIRST_COMPLETED,
            )
            for fut in done:
                ctx = pending.pop(fut, None)
                if not ctx:
                    continue
                doc_id = str(ctx.get("doc_id") or "")
                try:
                    rels = fut.result()
                except Exception as e:
                    record_error("extract", e, doc_id=doc_id)
                    continue
                ingest_relations_for_ctx(rels=list(rels or []), ctx=ctx)
                log(
                    f"relation-extract processed={stats['processed_points']} llm_calls={stats['llm_calls']} "
                    f"ingested_relations={stats['ingested_relations']}"
                )

        with ThreadPoolExecutor(max_workers=int(llm_workers)) as executor:
            for payload in _iter_points():
                stats["scanned_points"] += 1
                doc_id = str(payload.get("doc_id") or "").strip()
                if not doc_id:
                    continue

                company_nodes = payload.get("company_nodes") or []
                company_nodes = [str(c).strip() for c in company_nodes if str(c or "").strip()]
                mentioned_aliases = payload.get("mentioned_aliases") or []
                mentioned_aliases = [str(a).strip() for a in mentioned_aliases if str(a or "").strip()]

                has_anchor = False
                if anchor_codes and (set(company_nodes) & set(anchor_codes)):
                    has_anchor = True
                if (not has_anchor) and anchor_names and (set(mentioned_aliases) & set(anchor_names)):
                    has_anchor = True
                if not has_anchor:
                    stats["skipped_unanchored"] += 1
                    drain_pending(block=False)
                    continue

                text = str(payload.get("text") or "")
                if not text.strip():
                    drain_pending(block=False)
                    continue

                chunk_kind = str(payload.get("chunk_kind") or "")
                chunk_index = int(payload.get("chunk_index") or 0)
                notice_date = str(payload.get("notice_date") or "").strip()
                source_url = str(payload.get("source_url") or "").strip()
                source = str(payload.get("source") or "").strip() or "qdrant"
                title = str(payload.get("title") or "").strip()
                stock_code = str(payload.get("stock_code") or "").strip() or None
                stock_name = str(payload.get("stock_name") or "").strip() or None

                company_mentions: list[dict[str, str]] = []
                for code in company_nodes:
                    company_mentions.append({"code": code, "name": registry.lookup_name(code) or ""})

                meta = {
                    "doc_id": doc_id,
                    "chunk_kind": chunk_kind,
                    "chunk_index": chunk_index,
                    "notice_date": notice_date,
                    "source_url": source_url,
                    "title": title,
                    "source": source,
                }

                try:
                    _upsert_involved_in_edges(
                        doc_id=doc_id,
                        title=title,
                        notice_date=notice_date,
                        source=source,
                        source_url=source_url,
                        stock_code=stock_code,
                        stock_name=stock_name,
                        company_nodes=company_nodes,
                    )
                except Exception as e:
                    record_error("extract", e, doc_id=doc_id)
                    drain_pending(block=False)
                    continue

                # Candidate gating.
                if not _should_call_llm(text=text, company_nodes=company_nodes):
                    stats["skipped_no_signal"] += 1
                    drain_pending(block=False)
                    continue

                if max_llm_calls > 0 and int(stats["llm_calls"] or 0) >= max_llm_calls:
                    stats["skipped_llm_cap"] += 1
                    drain_pending(block=False)
                    continue

                if _maybe_skip_llm_for_doc(doc_id):
                    stats["skipped_chunk_cap"] += 1
                    drain_pending(block=False)
                    continue

                ctx = _build_ctx(
                    doc_id=doc_id,
                    text=text,
                    chunk_kind=chunk_kind,
                    chunk_index=chunk_index,
                    notice_date=notice_date,
                    source_url=source_url,
                    meta=meta,
                    method="llm",
                )

                fut = executor.submit(
                    _extract_relations_with_llm,
                    text=text,
                    company_mentions=company_mentions,
                    meta=meta,
                    model=model_name,
                    timeout_s=llm_timeout_s,
                    max_completion_tokens=512,
                )
                pending[fut] = ctx
                stats["llm_calls"] += 1
                log(f"relation-extract queued llm_calls={stats['llm_calls']} doc={doc_id} chunk={chunk_kind}:{chunk_index}")

                drain_pending(block=False)
                while len(pending) >= max_pending:
                    drain_pending(block=True)

            while pending:
                drain_pending(block=True)
    else:
        for payload in _iter_points():
            stats["scanned_points"] += 1
            doc_id = str(payload.get("doc_id") or "").strip()
            if not doc_id:
                continue

            company_nodes = payload.get("company_nodes") or []
            company_nodes = [str(c).strip() for c in company_nodes if str(c or "").strip()]
            mentioned_aliases = payload.get("mentioned_aliases") or []
            mentioned_aliases = [str(a).strip() for a in mentioned_aliases if str(a or "").strip()]

            has_anchor = False
            if anchor_codes and (set(company_nodes) & set(anchor_codes)):
                has_anchor = True
            if (not has_anchor) and anchor_names and (set(mentioned_aliases) & set(anchor_names)):
                has_anchor = True
            if not has_anchor:
                stats["skipped_unanchored"] += 1
                continue

            text = str(payload.get("text") or "")
            if not text.strip():
                continue

            chunk_kind = str(payload.get("chunk_kind") or "")
            chunk_index = int(payload.get("chunk_index") or 0)
            notice_date = str(payload.get("notice_date") or "").strip()
            source_url = str(payload.get("source_url") or "").strip()
            source = str(payload.get("source") or "").strip() or "qdrant"
            title = str(payload.get("title") or "").strip()
            stock_code = str(payload.get("stock_code") or "").strip() or None
            stock_name = str(payload.get("stock_name") or "").strip() or None

            company_mentions: list[dict[str, str]] = []
            for code in company_nodes:
                company_mentions.append({"code": code, "name": registry.lookup_name(code) or ""})

            meta = {
                "doc_id": doc_id,
                "chunk_kind": chunk_kind,
                "chunk_index": chunk_index,
                "notice_date": notice_date,
                "source_url": source_url,
                "title": title,
                "source": source,
            }

            try:
                _upsert_involved_in_edges(
                    doc_id=doc_id,
                    title=title,
                    notice_date=notice_date,
                    source=source,
                    source_url=source_url,
                    stock_code=stock_code,
                    stock_name=stock_name,
                    company_nodes=company_nodes,
                )
            except Exception as e:
                record_error("extract", e, doc_id=doc_id)
                continue

            # Candidate gating (only for real LLM extraction).
            if extractor_fn is None and not _should_call_llm(text=text, company_nodes=company_nodes):
                stats["skipped_no_signal"] += 1
                continue

            try:
                if extractor_fn is not None:
                    rels = extractor_fn(text=text, company_mentions=company_mentions, meta=meta)
                    ctx = _build_ctx(
                        doc_id=doc_id,
                        text=text,
                        chunk_kind=chunk_kind,
                        chunk_index=chunk_index,
                        notice_date=notice_date,
                        source_url=source_url,
                        meta=meta,
                        method="extractor",
                    )
                    ingest_relations_for_ctx(rels=list(rels or []), ctx=ctx)
                    continue

                if max_llm_calls > 0 and int(stats["llm_calls"] or 0) >= max_llm_calls:
                    stats["skipped_llm_cap"] += 1
                    continue

                if _maybe_skip_llm_for_doc(doc_id):
                    stats["skipped_chunk_cap"] += 1
                    continue

                rels = _extract_relations_with_llm(
                    text=text,
                    company_mentions=company_mentions,
                    meta=meta,
                    model=model_name,
                    timeout_s=llm_timeout_s,
                    max_completion_tokens=512,
                )
                stats["llm_calls"] += 1
                ctx = _build_ctx(
                    doc_id=doc_id,
                    text=text,
                    chunk_kind=chunk_kind,
                    chunk_index=chunk_index,
                    notice_date=notice_date,
                    source_url=source_url,
                    meta=meta,
                    method="llm",
                )
                ingest_relations_for_ctx(rels=list(rels or []), ctx=ctx)
                log(
                    f"relation-extract processed={stats['processed_points']} llm_calls={stats['llm_calls']} "
                    f"ingested_relations={stats['ingested_relations']}"
                )
            except Exception as e:
                record_error("extract", e, doc_id=doc_id)

    try:
        neo4j_store.close_driver()
    except Exception:
        pass

    return stats
