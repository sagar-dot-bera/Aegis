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
from aegis.application.routing import ProviderUnavailable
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
        body = json.loads(request.content)
        assert body["max_tokens"] == (512 if body["stream"] else 32)
        if body["stream"]:
            return httpx.Response(
                200,
                text='data: {"choices":[{"delta":{"content":"ok"},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n',
            )
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "ok"}, "finish_reason": "length"}]
            },
        )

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
                "max_tokens": 32,
                "messages": [{"role": "user", "content": "alice@example.com"}],
            },
        )
        assert response.status_code == 200 and response.json()["content"] == "ok"
        assert response.json()["finish_reason"] == "length"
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
        for sensitivity, status in (("restricted", 403), ("confidential", 403)):
            rejected = client.post(
                "/v1/inference",
                headers={"Authorization": "Bearer client-key"},
                json={
                    "model": "gemini",
                    "sensitivity": sensitivity,
                    "messages": [{"role": "user", "content": "alice@example.com"}],
                },
            )
            assert rejected.status_code == status
        over_limit = client.post(
            "/v1/inference",
            headers={"Authorization": "Bearer client-key"},
            json={
                "model": "gemini",
                "max_output_tokens": 513,
                "messages": [{"role": "user", "content": "hello"}],
            },
        )
        assert over_limit.status_code == 422
        assert (
            "alice@example.com"
            not in client.get(
                "/metrics",
                headers={"Authorization": "Bearer client-key"},
            ).text
        )
        assert len(calls) == 2


def test_failed_attempt_usage_and_same_prepared_payload(monkeypatch) -> None:
    calls = []

    def respond(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        calls.append(payload)
        assert "alice@example.com" not in str(payload)
        if len(calls) == 1:
            return httpx.Response(
                500,
                headers={"Retry-After": "0"},
                json={"usage": {"prompt_tokens": 4, "completion_tokens": 2}},
            )
        content = payload["messages"][0]["content"]
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": content}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 5},
            },
        )

    monkeypatch.setattr(http, "HorizonDetector", lambda *args: PatternDetector())
    config = Settings(
        api_key=SecretStr("gateway-key"),
        routing_strategy="lowest_cost",
        privacy_action=PrivacyAction.TOKENIZE,
        allowed_destinations=frozenset({"google"}),
        provider_retries=1,
        providers=(
            ProviderConfig(
                alias="gemini",
                destination="google",
                provider_model="m",
                kind="gemini",
                api_key=SecretStr("provider-key"),
            ),
        ),
    )
    app = create_app(config, provider_transport=httpx.MockTransport(respond))
    with TestClient(app) as client:
        headers = {"Authorization": "Bearer gateway-key"}
        result = client.post(
            "/v1/inference",
            headers=headers,
            json={
                "model": "gemini",
                "messages": [{"role": "user", "content": "alice@example.com"}],
            },
        )
        assert result.status_code == 200
        assert result.json()["content"] == "alice@example.com"
        assert result.json()["usage"] == {"prompt_tokens": 5, "completion_tokens": None}
        assert len(calls) == 2 and calls[0] == calls[1]
        metrics = client.get("/metrics", headers=headers).text
        assert 'aegis_reported_tokens_total{direction="input"} 9' in metrics
        assert 'aegis_reported_tokens_total{direction="output"} 2' in metrics
        assert 'aegis_provider_usage_records_total{status="complete"} 1' in metrics
        assert 'aegis_provider_usage_records_total{status="incomplete"} 1' in metrics
        assert "alice@example.com" not in metrics


@pytest.mark.parametrize("tool_calls", [[], [{"id": "call"}]])
@pytest.mark.parametrize("done_marker", ["", "data: [DONE]\n\n"])
def test_gemini_sse_handles_terminal_metadata_and_clean_eof(
    tool_calls, done_marker
) -> None:
    async def run() -> None:
        frames = [
            {"choices": [{"delta": {"content": "ok"}, "finish_reason": None}]},
            {
                "choices": [
                    {
                        "delta": {
                            "role": "assistant",
                            "tool_calls": tool_calls,
                            "provider_metadata": {"terminal": True},
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 54,
                    "completion_tokens": 48,
                    "total_tokens": 405,
                },
            },
        ]
        body = (
            "".join(f"data: {json.dumps(frame)}\n\n" for frame in frames) + done_marker
        )
        request = InferenceRequest("gemini-test", (Message("user", "hello"),), True)
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(lambda _: httpx.Response(200, text=body)),
        ) as client:
            events = GeminiProvider("key", client).stream(request)
            assert (await anext(events)).content == "ok"
            if tool_calls:
                with pytest.raises(ProviderUnavailable):
                    await anext(events)
            else:
                done = await anext(events)
                assert done.kind == "done"
                assert done.usage.output_tokens == 351
                assert done.usage.reasoning_tokens == 303
                await events.aclose()

    asyncio.run(run())
