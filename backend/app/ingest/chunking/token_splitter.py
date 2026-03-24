from __future__ import annotations

from functools import lru_cache
from typing import List

import tiktoken

DEFAULT_ENCODING_NAME = "cl100k_base"


@lru_cache(maxsize=4)
def get_encoding(name: str = DEFAULT_ENCODING_NAME):
    return tiktoken.get_encoding(name)


def split_text_by_tokens(
    text: str,
    *,
    max_tokens: int = 600,
    overlap_tokens: int = 100,
    encoding_name: str = DEFAULT_ENCODING_NAME,
) -> List[str]:
    """
    Split text into token windows. Each chunk is <= max_tokens with overlap_tokens overlap.
    """
    if text is None:
        return []
    text = str(text)
    if not text.strip():
        return []

    if overlap_tokens < 0 or max_tokens <= 0:
        raise ValueError("max_tokens must be > 0 and overlap_tokens must be >= 0")
    if overlap_tokens >= max_tokens:
        raise ValueError("overlap_tokens must be < max_tokens")

    enc = get_encoding(encoding_name)
    tokens = enc.encode(text)
    if len(tokens) <= max_tokens:
        return [text]

    chunks: List[str] = []
    start = 0
    n = len(tokens)
    while start < n:
        end = min(start + max_tokens, n)
        chunks.append(enc.decode(tokens[start:end]))
        if end >= n:
            break
        start = end - overlap_tokens

    return chunks

