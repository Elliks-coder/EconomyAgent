from pathlib import Path


class _FakeResp:
    def __init__(self, *, content: bytes, text: str = "", status_code: int = 200):
        self.content = content
        self.text = text
        self.status_code = status_code
        self.headers = {"content-type": "application/pdf"}

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


class _FakeSession:
    def __init__(self, resps):
        self._resps = list(resps)
        self.calls = []

    def get(self, url, **kwargs):
        self.calls.append((url, kwargs))
        return self._resps.pop(0)


def test_solve_dfcfw_cookie_challenge_returns_cookie_dict(monkeypatch):
    from app.ingest.sources.pdf_download import solve_dfcfw_cookie_challenge
    import app.ingest.sources.pdf_download as pdf_download

    def _fake_node(js: str):
        return ["__tst_status=1#;", "EO_Bot_Ssid=2;"]

    monkeypatch.setattr(pdf_download, "_node_eval_cookie_assignments", _fake_node)

    cookies = solve_dfcfw_cookie_challenge("<script>/* challenge */</script>")
    assert cookies == {"__tst_status": "1#", "EO_Bot_Ssid": "2"}


def test_download_pdf_with_bypass_retries_when_first_is_js_challenge(monkeypatch):
    from app.ingest.sources.pdf_download import download_pdf
    import app.ingest.sources.pdf_download as pdf_download

    def _fake_solve(_text: str):
        return {"__tst_status": "1#", "EO_Bot_Ssid": "2"}

    monkeypatch.setattr(pdf_download, "solve_dfcfw_cookie_challenge", _fake_solve)

    sess = _FakeSession(
        [
            _FakeResp(content=b"<script>challenge</script>", text="<script>challenge</script>"),
            _FakeResp(content=b"%PDF-1.7\\n...binary..."),
        ]
    )
    dest = Path(__file__).resolve().parent / "fixtures" / "out_demo.pdf"
    if dest.exists():
        dest.unlink()

    out = download_pdf("https://pdf.dfcfw.com/pdf/demo.pdf", dest=dest, session=sess)
    assert out.exists()
    assert out.read_bytes().startswith(b"%PDF-")
    # Ensure we did 2 requests
    assert len(sess.calls) == 2
    out.unlink()
