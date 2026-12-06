import asyncio
import json

import httpx
import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr, ValidationError

from aegis.adapters import http
from aegis.adapters.detection import PatternDetector
from aegis.adapters.gemini_provider import GEMINI_BASE_URL, GeminiProvider
from aegis.adapters.http import ProviderConfig, Settings, create_app
from aegis.domain.contracts import InferenceRequest, Message, PrivacyAction


def test_gemini_adapter_uses_google_endpoint_and_key() -> None:
    async def run() -> None:
        calls = []

        def handler(request: httpx.Request) -> httpx.Response:
            calls.append(request)
            assert str(request.url) == GEMINI_BASE_URL + "/chat/completions"
            assert request.headers["Authorization"] == "Bearer test-key"
            data = json.loads(request.content)
            assert data["model"] == "gemini-test"
            if data["stream"]:
                return httpx.Response(
                    200,
                    text='data: {"choices":[{"delta":{"content":"hello"},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n',
                )
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": "hello"}}],
                    "usage": {"prompt_tokens": 2, "completion_tokens": 1},
                },
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            provider = GeminiProvider("test-key", client)
            request = InferenceRequest("gemini-test", (Message("user", "hello"),))
            response = await provider.infer(request)
            assert response.content == "hello" and response.usage.input_tokens == 2
            events = [event async for event in provider.stream(request)]
            assert [(event.kind, event.content) for event in events] == [
                ("content", "hello"),
                ("done", ""),
            ]
            assert len(calls) == 2

    asyncio.run(run())


def test_gemini_configuration_rejects_custom_endpoint() -> None:
    with pytest.raises(ValidationError):
        ProviderConfig(
            alias="g",
            destination="google",
            provider_model="m",
            kind="gemini",
            base_url="https://example.com",
            api_key=SecretStr("key"),
        )


def test_gemini_gateway_sanitizes_before_transmission(monkeypatch) -> None:
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        assert str(request.url) == GEMINI_BASE_URL + "/chat/completions"
        assert b"alice@example.com" not in request.content
        assert b"[REDACTED]" in request.content
        if json.loads(request.content)["stream"]:
            return httpx.Response(
                200,
                text='data: {"choices":[{"delta":{"content":"ok"},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n',
            )
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    original_client = httpx.AsyncClient
    monkeypatch.setattr(http, "HorizonDetector", lambda *args: PatternDetector())
    monkeypatch.setattr(
        http.httpx,
        "AsyncClient",
        lambda: original_client(transport=httpx.MockTransport(handler)),
    )
    settings = Settings(
        api_key=SecretStr("client-key"),
        routing_strategy="lowest_cost",
        privacy_action=PrivacyAction.REDACT,
        allowed_destinations=frozenset({"google"}),
        providers=(
            ProviderConfig(
                alias="gemini",
                destination="google",
                provider_model="gemini-test",
                kind="gemini",
                api_key=SecretStr("provider-key"),
                streaming=True,
            ),
        ),
    )
    with TestClient(create_app(settings)) as client:
        response = client.post(
            "/v1/inference",
            headers={"Authorization": "Bearer client-key"},
            json={
                "model": "gemini",
                "messages": [{"role": "user", "content": "alice@example.com"}],
            },
        )
        assert response.status_code == 200 and response.json()["content"] == "ok"
        streamed = client.post(
            "/v1/inference",
            headers={"Authorization": "Bearer client-key"},
            json={
                "model": "gemini",
                "messages": [{"role": "user", "content": "alice@example.com"}],
                "stream": True,
            },
        )
        assert streamed.status_code == 200 and '"type": "done"' in streamed.text
        assert len(calls) == 2
