from __future__ import annotations

from typing import Any, Dict, List

from docling_core.types.doc.document import TableItem


def table_item_to_matrix(table: TableItem) -> List[List[str]]:
    """
    Serialize a docling `TableItem` into a dense matrix of strings.

    Note: docling uses half-open ranges for offsets:
    - row indices: start_row_offset_idx <= r < end_row_offset_idx
    - col indices: start_col_offset_idx <= c < end_col_offset_idx
    """
    data = table.data
    cells = list(getattr(data, "table_cells", []) or [])

    num_rows = int(getattr(data, "num_rows", 0) or 0)
    num_cols = int(getattr(data, "num_cols", 0) or 0)

    # Fall back to inferred sizes if docling doesn't populate num_rows/num_cols.
    if num_rows <= 0:
        num_rows = max((int(c.end_row_offset_idx) for c in cells), default=0)
    if num_cols <= 0:
        num_cols = max((int(c.end_col_offset_idx) for c in cells), default=0)

    if num_rows <= 0 or num_cols <= 0:
        return []

    matrix: List[List[str]] = [["" for _ in range(num_cols)] for _ in range(num_rows)]

    for cell in cells:
        txt = (cell.text or "").strip()
        if not txt:
            continue
        r0 = int(cell.start_row_offset_idx)
        r1 = int(cell.end_row_offset_idx)
        c0 = int(cell.start_col_offset_idx)
        c1 = int(cell.end_col_offset_idx)

        # Clamp to bounds for safety.
        r0 = max(0, min(r0, num_rows))
        r1 = max(0, min(r1, num_rows))
        c0 = max(0, min(c0, num_cols))
        c1 = max(0, min(c1, num_cols))

        for r in range(r0, r1):
            for c in range(c0, c1):
                # Repeat text across spanned cells for a dense representation.
                matrix[r][c] = txt

    return matrix


def matrix_to_markdown(matrix: List[List[str]]) -> str:
    """
    Convert a table matrix into a simple GitHub-flavored markdown table.
    """
    if not matrix:
        return ""
    num_cols = max((len(r) for r in matrix), default=0)
    if num_cols <= 0:
        return ""

    def norm_row(row: List[str]) -> List[str]:
        row = list(row or [])
        if len(row) < num_cols:
            row.extend([""] * (num_cols - len(row)))
        return [str(x or "").replace("\n", " ").strip() for x in row[:num_cols]]

    header = norm_row(matrix[0])
    sep = ["---"] * num_cols
    body = [norm_row(r) for r in matrix[1:]]

    def fmt(row: List[str]) -> str:
        return "|" + "|".join(row) + "|"

    lines = [fmt(header), fmt(sep)]
    lines.extend(fmt(r) for r in body)
    return "\n".join(lines)


def table_matrix_to_json(matrix: List[List[str]]) -> Dict[str, Any]:
    if not matrix:
        return {"num_rows": 0, "num_cols": 0, "cells": []}
    num_rows = len(matrix)
    num_cols = max((len(r) for r in matrix), default=0)
    return {"num_rows": num_rows, "num_cols": num_cols, "cells": matrix}

