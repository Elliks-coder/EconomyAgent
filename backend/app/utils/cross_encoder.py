from __future__ import annotations

from functools import lru_cache
from typing import List, Sequence


@lru_cache(maxsize=2)
def _load_hf_reranker(model_name: str):
    """
    Lazily load the HF Cross-Encoder to avoid importing heavy deps in test runs.
    """
    try:
        import torch  # type: ignore
        from transformers import (  # type: ignore
            AutoModelForSequenceClassification,
            AutoTokenizer,
        )
    except Exception as e:  # pragma: no cover
        raise RuntimeError(
            "Cross-Encoder dependencies are missing. Install `torch` and `transformers`."
        ) from e

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    return tokenizer, model, device, torch


def score_pairs(
    *,
    query: str,
    docs: Sequence[str],
    model_name: str,
    batch_size: int = 8,
    max_length: int = 512,
) -> List[float]:
    """
    Cross-Encoder scoring for (query, doc) pairs.

    Returns a list of floats in [0, 1] (sigmoid(logit)).
    """
    q = (query or "").strip()
    if not q or not docs:
        return []

    tokenizer, model, device, torch = _load_hf_reranker(model_name)
    bs = max(1, int(batch_size or 1))
    ml = max(32, int(max_length or 512))

    scores: list[float] = []
    doc_list = list(docs)
    for i in range(0, len(doc_list), bs):
        batch_docs = doc_list[i : i + bs]
        inputs = tokenizer(
            [q] * len(batch_docs),
            batch_docs,
            padding=True,
            truncation=True,
            max_length=ml,
            return_tensors="pt",
        )
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.no_grad():
            logits = model(**inputs).logits

        # bge-reranker models commonly output shape [batch, 1].
        logits = logits.squeeze(-1)
        probs = torch.sigmoid(logits).detach().cpu().tolist()
        scores.extend([float(p) for p in probs])

    return scores

