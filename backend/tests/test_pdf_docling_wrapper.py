def test_docling_pdf_wrapper_returns_markdown_and_tables(monkeypatch):
    import app.ingest.parsers.pdf_docling as pdf_docling

    class _FakeDoc:
        def __init__(self):
            self.tables = ["t1"]

        def export_to_markdown(self, *args, **kwargs):
            return "## A\nhello"

    class _FakeRes:
        def __init__(self):
            self.document = _FakeDoc()

    class _FakeConverter:
        def __init__(self, *args, **kwargs):
            pass

        def convert(self, *args, **kwargs):
            return _FakeRes()

    monkeypatch.setattr(pdf_docling, "DocumentConverter", _FakeConverter)

    md, tables = pdf_docling.convert_pdf_to_markdown_and_tables("fake.pdf")
    assert md.startswith("## A")
    assert tables == ["t1"]

