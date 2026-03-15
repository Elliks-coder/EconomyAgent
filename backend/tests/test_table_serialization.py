from docling_core.types.doc.document import TableCell, TableData, TableItem


def test_table_item_serializes_to_matrix_and_markdown():
    from app.ingest.parsers.table_serialization import (
        matrix_to_markdown,
        table_item_to_matrix,
    )

    cells = [
        TableCell(
            start_row_offset_idx=0,
            end_row_offset_idx=1,
            start_col_offset_idx=0,
            end_col_offset_idx=1,
            text="A",
            column_header=True,
        ),
        TableCell(
            start_row_offset_idx=0,
            end_row_offset_idx=1,
            start_col_offset_idx=1,
            end_col_offset_idx=2,
            text="B",
            column_header=True,
        ),
        TableCell(
            start_row_offset_idx=1,
            end_row_offset_idx=2,
            start_col_offset_idx=0,
            end_col_offset_idx=1,
            text="1",
        ),
        TableCell(
            start_row_offset_idx=1,
            end_row_offset_idx=2,
            start_col_offset_idx=1,
            end_col_offset_idx=2,
            text="2",
        ),
    ]
    data = TableData(table_cells=cells, num_rows=2, num_cols=2)
    table = TableItem(self_ref="#/tables/0", data=data)

    matrix = table_item_to_matrix(table)
    assert matrix == [["A", "B"], ["1", "2"]]

    md = matrix_to_markdown(matrix)
    assert "|A|B|" in md.replace(" ", "")
    assert "|1|2|" in md.replace(" ", "")


def test_table_description_heuristic_mentions_shape_and_headers():
    from app.ingest.parsers.table_describe import describe_table_from_matrix

    desc = describe_table_from_matrix([["A", "B"], ["1", "2"]])
    assert "2 行" in desc
    assert "2 列" in desc
    assert "A" in desc and "B" in desc


def test_describe_table_can_use_llm_fallback_when_enabled(monkeypatch):
    import app.ingest.parsers.table_describe as td

    matrix = [["c1", "c2"]] + [["x", "y"] for _ in range(60)]

    def _fake_llm(_matrix):
        return "LLM_DESC"

    monkeypatch.setattr(td, "_llm_describe_table_from_matrix", _fake_llm)

    out = td.describe_table(matrix, llm_fallback=True)
    assert out == "LLM_DESC"


def test_describe_table_defaults_to_heuristic_when_disabled():
    import app.ingest.parsers.table_describe as td

    matrix = [["c1", "c2"], ["x", "y"]]
    out = td.describe_table(matrix, llm_fallback=False)
    assert "表格包含" in out
