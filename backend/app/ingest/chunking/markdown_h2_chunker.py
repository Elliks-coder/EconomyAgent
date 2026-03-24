from __future__ import annotations

import re
from typing import List

from app.ingest.chunking.token_splitter import split_text_by_tokens


_H2_RE = re.compile(r"^##\s+(?P<title>.+?)\s*$")


def extract_h2_titles(markdown: str) -> List[str]:
    if markdown is None:
        return []
    markdown = str(markdown).replace("\r\n", "\n").replace("\r", "\n")
    titles: List[str] = []
    for line in markdown.split("\n"):
        m = _H2_RE.match(line)
        if m:
            titles.append(m.group("title").strip())
    return titles


def split_markdown_h2_sections(markdown: str) -> List[str]:
    """
    Split markdown by H2 headings ("## ").

    Content before the first H2 is kept as a standalone section (preamble).
    """
    if markdown is None:
        return []
    markdown = str(markdown).replace("\r\n", "\n").replace("\r", "\n")
    lines = markdown.split("\n")

    sections: List[str] = []
    buf: List[str] = []

    for line in lines:
        if line.startswith("## "):
            if "".join(buf).strip():
                sections.append("\n".join(buf).strip())
            buf = [line]
        else:
            buf.append(line)

    if "".join(buf).strip():
        sections.append("\n".join(buf).strip())
    return sections


def chunk_markdown_h2(
    markdown: str,
    *,
    max_tokens: int = 600,
    overlap_tokens: int = 100,
) -> List[str]:
    """
    PDF markdown chunking rule:
    - split by H2 sections
    - if a section exceeds max_tokens: token-window split (600/100 by default)
    """
    chunks: List[str] = []
    for section in split_markdown_h2_sections(markdown):
        chunks.extend(
            split_text_by_tokens(
                section, max_tokens=max_tokens, overlap_tokens=overlap_tokens
            )
        )
    return chunks

