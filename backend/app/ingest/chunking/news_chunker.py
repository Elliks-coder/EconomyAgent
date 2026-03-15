from __future__ import annotations

import re
from typing import List

from app.ingest.chunking.token_splitter import split_text_by_tokens


def split_paragraphs(text: str) -> List[str]:
    """
    Split a news article into paragraphs using blank lines.
    """
    if text is None:
        return []
    text = str(text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    paras = [p.strip() for p in re.split(r"\n\s*\n+", text) if p.strip()]
    return paras


def chunk_news(
    text: str,
    *,
    max_tokens: int = 600,
    overlap_tokens: int = 100,
) -> List[str]:
    """
    News chunking rule:
    - split by paragraph
    - if a paragraph exceeds max_tokens: token-window split within that paragraph (600/100 by default)
    """
    chunks: List[str] = []
    for para in split_paragraphs(text):
        para_chunks = split_text_by_tokens(
            para, max_tokens=max_tokens, overlap_tokens=overlap_tokens
        )
        chunks.extend(para_chunks)
    return chunks

