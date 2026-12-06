"""Gemini's text-chat adapter using Google's OpenAI-compatible endpoint."""

import httpx

from aegis.adapters.openai_provider import OpenAICompatibleProvider

GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai"


class GeminiProvider(OpenAICompatibleProvider):
    def __init__(
        self, api_key: str, client: httpx.AsyncClient, stream_usage: bool = False
    ) -> None:
        super().__init__(GEMINI_BASE_URL, api_key, client, stream_usage)
