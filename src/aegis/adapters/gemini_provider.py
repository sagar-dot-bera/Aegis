"""Gemini's text-chat adapter using Google's OpenAI-compatible endpoint."""

from dataclasses import replace
from typing import Any

import httpx

from aegis.adapters.openai_provider import OpenAICompatibleProvider
from aegis.adapters.response_limits import DEFAULT_RESPONSE_LIMITS, ResponseLimits
from aegis.domain.contracts import Usage

GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai"


def normalize_gemini_usage(usage: Usage | None) -> Usage | None:
    """Include thinking when Gemini reports candidate tokens and a larger total."""
    if (
        usage is None
        or usage.total_tokens is None
        or usage.input_tokens is None
        or usage.output_tokens is None
    ):
        return usage
    extra = usage.total_tokens - usage.input_tokens - usage.output_tokens
    if extra <= 0:
        return usage
    return replace(
        usage,
        output_tokens=usage.output_tokens + extra,
        reasoning_tokens=usage.reasoning_tokens
        if usage.reasoning_tokens is not None
        else extra,
    )


class GeminiProvider(OpenAICompatibleProvider):
    _allow_terminal_eof = True

    def __init__(
        self,
        api_key: str,
        client: httpx.AsyncClient,
        stream_usage: bool = False,
        limits: ResponseLimits = DEFAULT_RESPONSE_LIMITS,
    ) -> None:
        super().__init__(GEMINI_BASE_URL, api_key, client, stream_usage, limits=limits)

    def _normalize_usage(self, usage: Usage | None) -> Usage | None:
        return normalize_gemini_usage(usage)

    def _validate_stream_delta(
        self, delta: dict[str, Any], finish_reason: str | None
    ) -> None:
        active = {
            key: value
            for key, value in delta.items()
            if value not in (None, "", [], {})
        }
        if finish_reason is not None:
            # Ignore Gemini terminal metadata: it is not user-visible content.
            if {"tool_calls", "function_call", "refusal"} & active.keys():
                raise ValueError("Unsupported Gemini terminal delta")
        else:
            super()._validate_stream_delta(active, finish_reason)
