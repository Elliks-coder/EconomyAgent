from __future__ import annotations

import os
from contextlib import nullcontext
from functools import lru_cache
from typing import Any, Callable

from app.core.config import settings

try:
    from langsmith import Client, traceable, tracing_context
except Exception:  # pragma: no cover - graceful fallback when SDK is unavailable
    Client = None
    traceable = None
    tracing_context = None


def langsmith_enabled() -> bool:
    return bool(settings.LANGSMITH_TRACING and str(settings.LANGSMITH_API_KEY or "").strip())


def configure_langsmith() -> dict[str, Any]:
    enabled = langsmith_enabled()
    os.environ["LANGSMITH_TRACING"] = "true" if enabled else "false"
    if str(settings.LANGSMITH_API_KEY or "").strip():
        os.environ["LANGSMITH_API_KEY"] = str(settings.LANGSMITH_API_KEY).strip()
    if str(settings.LANGSMITH_PROJECT or "").strip():
        os.environ["LANGSMITH_PROJECT"] = str(settings.LANGSMITH_PROJECT).strip()
    if str(settings.LANGSMITH_ENDPOINT or "").strip():
        os.environ["LANGSMITH_ENDPOINT"] = str(settings.LANGSMITH_ENDPOINT).strip()
    os.environ["LANGSMITH_TRACING_SAMPLING_RATE"] = str(settings.LANGSMITH_TRACING_SAMPLING_RATE)
    return get_langsmith_status()


@lru_cache(maxsize=1)
def get_langsmith_client() -> Any | None:
    if Client is None or not langsmith_enabled():
        return None
    return Client(
        api_key=str(settings.LANGSMITH_API_KEY).strip(),
        api_url=str(settings.LANGSMITH_ENDPOINT).strip(),
    )


def get_langsmith_status() -> dict[str, Any]:
    return {
        "enabled": langsmith_enabled(),
        "project": str(settings.LANGSMITH_PROJECT or "").strip(),
        "endpoint": str(settings.LANGSMITH_ENDPOINT or "").strip(),
        "has_api_key": bool(str(settings.LANGSMITH_API_KEY or "").strip()),
        "sdk_available": Client is not None,
        "sampling_rate": float(settings.LANGSMITH_TRACING_SAMPLING_RATE),
    }


def langsmith_traceable(*args, **kwargs):
    if traceable is None:
        if args and callable(args[0]) and len(args) == 1 and not kwargs:
            return args[0]

        def decorator(func: Callable[..., Any]) -> Callable[..., Any]:
            return func

        return decorator
    return traceable(*args, **kwargs)


def langsmith_tracing_context(*, enabled: bool | None = None, project_name: str | None = None):
    effective_enabled = langsmith_enabled() if enabled is None else bool(enabled)
    if tracing_context is None or not effective_enabled:
        return nullcontext()
    return tracing_context(
        project_name=project_name or str(settings.LANGSMITH_PROJECT or "").strip() or None,
        enabled=effective_enabled,
        client=get_langsmith_client(),
    )
