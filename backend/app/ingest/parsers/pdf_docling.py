from __future__ import annotations

from pathlib import Path
from typing import Any, List, Tuple

from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption


def convert_pdf_to_markdown_and_tables(
    source: str | Path,
    *,
    max_num_pages: int = 2_000,
    max_file_size: int = 200 * 1024 * 1024,
    do_ocr: bool = False,
) -> Tuple[str, List[Any]]:
    """
    Convert a PDF to markdown and extract docling tables.

    This is intentionally a thin wrapper around docling so we can:
    - control max pages / max file size
    - keep a stable interface for the rest of the ingestion pipeline
    """
    # Docling's PDF pipeline defaults to OCR which is very expensive. For most
    # A-share announcements and many PDF reports with embedded text, disabling
    # OCR is both faster and more stable. Turn it on only when needed.
    pipeline_opts = PdfPipelineOptions(do_ocr=bool(do_ocr), do_table_structure=True)
    converter = DocumentConverter(
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_opts)}
    )
    res = converter.convert(
        source,
        raises_on_error=True,
        max_num_pages=max_num_pages,
        max_file_size=max_file_size,
    )
    doc = res.document
    markdown = doc.export_to_markdown()
    tables = list(getattr(doc, "tables", []) or [])
    return markdown, tables
