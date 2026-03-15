from __future__ import annotations

import hashlib
import math
from typing import List

from openai import OpenAI

from app.core.config import settings


def _hash_embedding(text: str, dim: int) -> List[float]:
    """
    Deterministic local embedding used for tests/offline runs.
    """
    if dim <= 0:
        raise ValueError("dim must be > 0")

    # Generate pseudo-random but deterministic floats in [-1, 1], then L2-normalize.
    out: List[float] = []
    counter = 0
    while len(out) < dim:
        h = hashlib.blake2b(
            (text + f"#{counter}").encode("utf-8"),
            digest_size=64,
        ).digest()
        for i in range(0, len(h), 2):
            if len(out) >= dim:
                break
            v = int.from_bytes(h[i : i + 2], "little", signed=False)
            out.append((v / 65535.0) * 2.0 - 1.0)
        counter += 1

    norm = math.sqrt(sum(x * x for x in out)) or 1.0
    return [x / norm for x in out]


def embed_texts(texts: List[str]) -> List[List[float]]:
    """
    Returns embeddings for each input text.

    Modes:
    - dashscope (default): calls Aliyun DashScope OpenAI-compatible embeddings API
    - local: deterministic hash embeddings (no network), for tests/offline
    """
    mode = (settings.EMBEDDINGS_MODE or "").strip().lower()
    if mode == "local":
        dim = int(settings.LOCAL_EMBEDDINGS_DIM)
        return [_hash_embedding(t, dim) for t in texts]

    # Default to DashScope OpenAI-compatible embeddings endpoint.
    if not texts:
        return []

    api_key = (settings.ALIYUN_API_KEY or "").strip()
    if not api_key:
        raise ValueError(
            "ALIYUN_API_KEY is required for DashScope embeddings. "
            "Set it via environment variables or a backend/.env file, "
            "or switch to EMBEDDINGS_MODE=local for offline runs."
        )

    client = OpenAI(api_key=api_key, base_url=settings.DASHSCOPE_BASE_URL)
    # DashScope embeddings endpoint enforces a max batch size (commonly 10).
    # We batch requests to avoid provider-side 400 errors.
    max_batch_size = 10

    out: list[list[float]] = []
    for i in range(0, len(texts), max_batch_size):
        batch = texts[i : i + max_batch_size]
        resp = client.embeddings.create(model=settings.EMBEDDINGS_MODEL, input=batch)
        # Keep output ordering stable within each batch.
        data_sorted = sorted(resp.data, key=lambda d: d.index)
        out.extend([d.embedding for d in data_sorted])

    if len(out) != len(texts):
        raise ValueError(
            f"Embedding output length mismatch: expected {len(texts)}, got {len(out)}"
        )
    return out


def embed_query(text: str) -> List[float]:
    return embed_texts([text])[0]
