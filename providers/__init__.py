from __future__ import annotations

import importlib
from typing import Any

from providers.base import (
    ModelProvider,
    ModelResponse,
    StreamChunk,
    StreamingModelProvider,
    ToolCall,
    stream_or_complete,
)

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "FallbackProvider": ("providers.fallback", "FallbackProvider"),
    "GeminiProvider": ("providers.gemini", "GeminiProvider"),
    "OpenAICompatibleProvider": ("providers.openai_compat", "OpenAICompatibleProvider"),
    "ReplayDivergenceError": ("providers.replay", "ReplayDivergenceError"),
    "ReplayProvider": ("providers.replay", "ReplayProvider"),
    "get_provider": ("providers.factory", "get_provider"),
}


def __getattr__(name: str) -> Any:
    """Resolve adaptadores pesados e fábrica de provedores sob demanda."""
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    value = getattr(importlib.import_module(module_name), attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))


__all__ = [
    "ModelProvider",
    "ModelResponse",
    "StreamChunk",
    "StreamingModelProvider",
    "ToolCall",
    "stream_or_complete",
    "GeminiProvider",
    "OpenAICompatibleProvider",
    "FallbackProvider",
    "ReplayDivergenceError",
    "ReplayProvider",
    "get_provider",
]
