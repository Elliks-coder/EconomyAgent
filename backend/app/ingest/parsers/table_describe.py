from __future__ import annotations

from typing import List

from app.core.config import settings


def describe_table_from_matrix(matrix: List[List[str]], *, max_sample_rows: int = 5) -> str:
    """
    Heuristic table description intended for semantic search.

    We keep it deterministic and cheap by default. LLM fallback can be layered
    above this when desired.
    """
    if not matrix:
        return "表格为空。"

    num_rows = len(matrix)
    num_cols = max((len(r) for r in matrix), default=0)

    header = [str(x or "").strip() for x in (matrix[0] if matrix else [])]
    header = [h for h in header if h]

    lines: list[str] = []
    lines.append(f"表格包含 {num_rows} 行、{num_cols} 列。")
    if header:
        lines.append("表头列包括: " + "，".join(header[: min(len(header), 12)]) + "。")

    sample_rows = matrix[1 : 1 + max_sample_rows]
    if sample_rows:
        lines.append("示例行(前几行):")
        for r in sample_rows:
            r = [str(x or "").strip() for x in r]
            # Keep each row compact.
            compact = " | ".join([c for c in r if c][: min(len(r), 12)])
            if compact:
                lines.append(f"- {compact}")

    return "\n".join(lines).strip()


def _is_complex_table(matrix: List[List[str]]) -> bool:
    if not matrix:
        return False
    num_rows = len(matrix)
    num_cols = max((len(r) for r in matrix), default=0)
    # Cheap heuristic: big or wide tables are harder to read via raw markdown.
    return (num_rows * max(num_cols, 1)) > 400 or num_rows > 50 or num_cols > 12


def _llm_describe_table_from_matrix(matrix: List[List[str]]) -> str:
    """
    LLM fallback for complex tables. Keep this best-effort and safe:
    - if LLM fails, caller should fall back to heuristic description
    """
    from langchain_core.output_parsers import StrOutputParser
    from langchain_core.prompts import ChatPromptTemplate

    from app.core.llm import get_llm
    from app.ingest.parsers.table_serialization import matrix_to_markdown

    # Limit size: header + first 15 rows max.
    clipped = matrix[:16]
    md = matrix_to_markdown(clipped)
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "你是金融研究助理。请将表格内容用自然语言准确描述，便于向量检索。只基于表格内容，不要编造推断。",
            ),
            (
                "user",
                "请描述该表格。输出要求：1) 表格有多少行列 2) 表头字段含义 3) 关键数据点。\\n\\n表格(截断)：\\n{table_md}",
            ),
        ]
    )
    llm = get_llm(temperature=0.0)
    chain = prompt | llm | StrOutputParser()
    return chain.invoke({"table_md": md}).strip()


def describe_table(matrix: List[List[str]], *, llm_fallback: bool | None = None) -> str:
    """
    Main entry for table description.
    - Default: deterministic heuristic
    - If enabled and table is complex: best-effort LLM description, falling back to heuristic on failure
    """
    base = describe_table_from_matrix(matrix)
    use_llm = settings.TABLE_DESC_LLM_FALLBACK if llm_fallback is None else bool(llm_fallback)
    if not use_llm:
        return base
    if not _is_complex_table(matrix):
        return base
    try:
        out = _llm_describe_table_from_matrix(matrix)
        return out or base
    except Exception:
        return base
