from __future__ import annotations

from typing import Any, Sequence


def _truncate_text(s: str, max_chars: int | None) -> str:
    if not s:
        return ""
    if not max_chars or int(max_chars) <= 0:
        return s
    return s[: int(max_chars)]


def samples_to_ragas_dataset(
    samples: Sequence[dict[str, Any]],
    *,
    max_contexts: int | None = None,
    max_context_chars: int | None = None,
    max_response_chars: int | None = None,
):
    """
    Convert collected samples into a HuggingFace Dataset for RAGAS.

    RAGAS expects these default columns (single-turn):
    - user_input: question
    - response: agent answer
    - retrieved_contexts: list[str]
    """
    from datasets import Dataset  # local import keeps startup light

    rows: list[dict[str, Any]] = []
    for s in samples or []:
        q = str(s.get("question") or "").strip()
        a = _truncate_text(str(s.get("answer") or "").strip(), max_response_chars)
        ctxs = s.get("contexts") or []
        if not isinstance(ctxs, list):
            ctxs = [str(ctxs)]
        ctxs = [str(c or "").strip() for c in ctxs if str(c or "").strip()]
        if max_contexts and int(max_contexts) > 0:
            ctxs = ctxs[: int(max_contexts)]
        if max_context_chars and int(max_context_chars) > 0:
            ctxs = [_truncate_text(c, max_context_chars) for c in ctxs]
        if not q or not a:
            continue
        rows.append(
            {
                "user_input": q,
                "response": a,
                "retrieved_contexts": ctxs,
            }
        )

    return Dataset.from_list(rows)


def evaluate_with_ragas(
    *,
    samples: Sequence[dict[str, Any]],
    llm,
    embeddings,
    metrics: Sequence[Any],
    run_config=None,
    show_progress: bool = True,
    batch_size: int | None = None,
    max_contexts: int | None = None,
    max_context_chars: int | None = None,
    max_response_chars: int | None = None,
):
    """
    Runs ragas.evaluate() and returns the EvaluationResult.
    """
    from ragas import evaluate
    from ragas.embeddings import _LangchainEmbeddingsWrapper
    from ragas.llms import _LangchainLLMWrapper
    from ragas.run_config import RunConfig

    ds = samples_to_ragas_dataset(
        samples,
        max_contexts=max_contexts,
        max_context_chars=max_context_chars,
        max_response_chars=max_response_chars,
    )
    # DashScope (Qwen) may reject multi-completion requests when `enable_thinking=true`.
    # `bypass_n=True` forces ragas to generate multiple completions by repeating prompts
    # instead of sending the `n` parameter to the provider.
    rc = run_config or RunConfig()
    llm_wrapped = _LangchainLLMWrapper(langchain_llm=llm, run_config=rc, bypass_n=True)
    emb_wrapped = _LangchainEmbeddingsWrapper(embeddings=embeddings, run_config=rc)

    return evaluate(
        ds,
        metrics=list(metrics or []),
        llm=llm_wrapped,
        embeddings=emb_wrapped,
        run_config=rc,
        show_progress=bool(show_progress),
        batch_size=batch_size,
    )
