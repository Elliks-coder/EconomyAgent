from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path
from typing import Dict, List, Optional

import requests


_SCRIPT_RE = re.compile(r"<script>(?P<js>.*)</script>\s*$", flags=re.S | re.I)


def _extract_js_from_html(text: str) -> str:
    m = _SCRIPT_RE.search(text or "")
    if m:
        return m.group("js")
    return text or ""


def _node_eval_cookie_assignments(js: str) -> List[str]:
    """
    Executes the given JS in Node, capturing `document.cookie = ...` assignments.

    This is used to bypass pdf.dfcfw.com anti-bot challenges which respond with
    an obfuscated <script> that sets cookies and reloads the page.
    """
    node_code = """
const script = __SCRIPT__;
const cookies = [];
const document = {};
Object.defineProperty(document, 'cookie', {
  set(v) { cookies.push(String(v)); },
  get() { return cookies.join('; '); }
});
global.document = document;
global.setTimeout = function(){};
try { eval(script); } catch (e) { console.error('eval error', e); process.exit(2); }
console.log(JSON.stringify(cookies));
"""
    node_code = node_code.replace("__SCRIPT__", json.dumps(js))
    res = subprocess.run(
        ["node", "-e", node_code],
        capture_output=True,
        text=True,
        timeout=20,
    )
    if res.returncode != 0:
        raise RuntimeError(f"node eval failed: rc={res.returncode}, stderr={res.stderr[:200]}")
    out = (res.stdout or "").strip()
    return json.loads(out or "[]")


def solve_dfcfw_cookie_challenge(html_or_js: str) -> Dict[str, str]:
    js = _extract_js_from_html(html_or_js)
    assigns = _node_eval_cookie_assignments(js)

    cookies: Dict[str, str] = {}
    for a in assigns:
        # e.g. "__tst_status=2267724669#;" or "EO_Bot_Ssid=1922498560;"
        head = (a or "").split(";", 1)[0]
        if "=" not in head:
            continue
        k, v = head.split("=", 1)
        k = k.strip()
        v = v.strip()
        if k:
            cookies[k] = v
    return cookies


def download_pdf(
    url: str,
    *,
    dest: Path,
    timeout_s: int = 60,
    session: Optional[requests.Session] = None,
) -> Path:
    """
    Downloads a PDF from a URL. If the response is a dfcfw JS anti-bot challenge,
    it will compute cookies via Node and retry once.
    """
    sess = session or requests.Session()
    dest.parent.mkdir(parents=True, exist_ok=True)

    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
    r1 = sess.get(url, timeout=timeout_s, headers=headers)
    r1.raise_for_status()
    b1 = r1.content or b""
    if b1.startswith(b"%PDF-"):
        dest.write_bytes(b1)
        return dest

    cookies = solve_dfcfw_cookie_challenge(getattr(r1, "text", "") or "")
    if not cookies:
        raise ValueError("dfcfw PDF challenge detected but no cookies could be solved")

    cookie_header = "; ".join([f"{k}={v}" for k, v in cookies.items()])
    r2 = sess.get(url, timeout=timeout_s, headers={**headers, "Cookie": cookie_header})
    r2.raise_for_status()
    b2 = r2.content or b""
    if not b2.startswith(b"%PDF-"):
        raise ValueError("downloaded content is not a valid PDF after bypass attempt")

    dest.write_bytes(b2)
    return dest

