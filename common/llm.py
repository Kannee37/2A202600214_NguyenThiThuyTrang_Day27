"""LLM factory with Gemini key rotation.

The rest of the repo calls:
    get_llm().with_structured_output(PRAnalysis).invoke(...)

This module keeps that interface but lets you provide multiple Gemini API keys:
    GEMINI_API_KEYS=key1,key2,key3

When one key/model hits quota, rate-limit, or temporary 503 overload errors,
the wrapper tries the next key/model combination.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

from langchain_openai import ChatOpenAI


GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
QUOTA_ERROR_MARKERS = (
    "429",
    "500",
    "502",
    "503",
    "504",
    "quota",
    "rate limit",
    "rate_limit",
    "resource_exhausted",
    "insufficient_quota",
    "exceeded",
    "unavailable",
    "high demand",
    "temporarily",
    "permission_denied",
    "invalid api key",
    "api_key_invalid",
)


def _split_keys(value: str | None) -> list[str]:
    if not value:
        return []
    return [key.strip() for key in value.split(",") if key.strip()]


def _is_key_exhausted_error(exc: Exception) -> bool:
    message = str(exc).lower()
    return any(marker in message for marker in QUOTA_ERROR_MARKERS)


@dataclass
class RotatingStructuredLLM:
    """Structured-output wrapper that retries with the next API key on quota errors."""

    models: list[Any]
    active_index: int = 0

    def invoke(self, messages: Any, *args: Any, **kwargs: Any) -> Any:
        last_error: Exception | None = None
        for offset in range(len(self.models)):
            index = (self.active_index + offset) % len(self.models)
            try:
                result = self.models[index].invoke(messages, *args, **kwargs)
                self.active_index = index
                return result
            except Exception as exc:
                last_error = exc
                if not _is_key_exhausted_error(exc) or offset == len(self.models) - 1:
                    raise
        raise last_error or RuntimeError("No LLM models configured")

    async def ainvoke(self, messages: Any, *args: Any, **kwargs: Any) -> Any:
        last_error: Exception | None = None
        for offset in range(len(self.models)):
            index = (self.active_index + offset) % len(self.models)
            try:
                result = await self.models[index].ainvoke(messages, *args, **kwargs)
                self.active_index = index
                return result
            except Exception as exc:
                last_error = exc
                if not _is_key_exhausted_error(exc) or offset == len(self.models) - 1:
                    raise
        raise last_error or RuntimeError("No LLM models configured")


@dataclass
class RotatingChatLLM:
    """Small adapter exposing the ChatOpenAI methods used by this project."""

    clients: list[ChatOpenAI]

    def with_structured_output(self, schema: Any, **kwargs: Any) -> RotatingStructuredLLM:
        return RotatingStructuredLLM([
            client.with_structured_output(schema, **kwargs)
            for client in self.clients
        ])


def _gemini_clients(temperature: float) -> list[ChatOpenAI]:
    keys = _split_keys(os.environ.get("GEMINI_API_KEYS"))
    models = _split_keys(os.environ.get("LLM_MODELS")) or [
        os.environ.get("LLM_MODEL", "gemini-2.5-flash-lite")
    ]
    base_url = os.environ.get("GEMINI_BASE_URL", GEMINI_BASE_URL)
    return [
        ChatOpenAI(
            model=model,
            base_url=base_url,
            api_key=key,
            temperature=temperature,
        )
        for key in keys
        for model in models
    ]


def _openrouter_client(temperature: float) -> ChatOpenAI | None:
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        return None
    return ChatOpenAI(
        model=os.environ.get("LLM_MODEL", "openai/gpt-4o-mini"),
        base_url=os.environ.get("LLM_BASE_URL", "https://openrouter.ai/api/v1"),
        api_key=api_key,
        temperature=temperature,
    )


def get_llm(temperature: float = 0.2) -> RotatingChatLLM:
    """Return an OpenAI-compatible chat model wrapper.

    Priority:
    1. GEMINI_API_KEYS=key1,key2,key3 using gemini-2.5-flash-lite by default.
    2. OPENROUTER_API_KEY fallback for the original lab setup.
    """
    clients = _gemini_clients(temperature)
    if not clients:
        openrouter = _openrouter_client(temperature)
        if openrouter is not None:
            clients = [openrouter]

    if not clients:
        raise RuntimeError(
            "No LLM API key is set. Add GEMINI_API_KEYS=key1,key2,key3 "
            "or OPENROUTER_API_KEY=... to .env"
        )
    return RotatingChatLLM(clients)
