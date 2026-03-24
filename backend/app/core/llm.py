from __future__ import annotations

from typing import Any, Mapping

from langchain_openai import ChatOpenAI

from app.core.config import settings


# Since Aliyun BaiLian provides an OpenAI-compatible API, we can use ChatOpenAI.
def get_llm(
    temperature: float = 0.1,
    max_retries: int = 3,
    model: str | None = None,
    timeout: float | None = None,
    max_completion_tokens: int | None = None,
    *,
    # DashScope compatible-mode is more reliable with ChatCompletions than the new Responses API.
    use_responses_api: bool = False,
    # Provider-specific params, e.g. {"enable_thinking": False} for Qwen on DashScope.
    extra_body: Mapping[str, Any] | None = None,
    default_headers: Mapping[str, str] | None = None,
) -> ChatOpenAI:
    effective_timeout = timeout if timeout is not None else float(settings.LLM_TIMEOUT_SECONDS or 90)
    return ChatOpenAI(
        api_key=settings.ALIYUN_API_KEY,
        base_url=settings.DASHSCOPE_BASE_URL,
        model=(model or settings.MODEL_NAME),
        temperature=temperature,
        timeout=effective_timeout,
        max_retries=max_retries,
        max_completion_tokens=max_completion_tokens,
        use_responses_api=bool(use_responses_api),
        extra_body=dict(extra_body) if extra_body else None,
        default_headers=dict(default_headers) if default_headers else None,
    )


def get_compact_llm(
    temperature: float = 0.0,
    max_retries: int = 1,
    timeout: float | None = None,
) -> ChatOpenAI:
    return get_llm(
        temperature=temperature,
        max_retries=max_retries,
        timeout=timeout,
        model=settings.COMPACT_MODEL,
        use_responses_api=False,
        extra_body={"enable_thinking": False},
    )
