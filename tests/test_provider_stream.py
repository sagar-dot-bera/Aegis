import asyncio

import httpx
import pytest

from aegis.adapters.openai_provider import OpenAICompatibleProvider
from aegis.application.routing import ProviderUnavailable
from aegis.domain.contracts import InferenceRequest, Message


def test_stream_translates_content_and_requires_done() -> None:
    async def run() -> None:
        body = (
            'data: {"choices":[{"index":0,"delta":{"role":"assistant","content":"hello"}}]}\n\n'
            'data: {"choices":[{"index":0,"delta":{"content":" world"},"finish_reason":"stop"}]}\n\n'
            "data: [DONE]\n\n"
        )
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda request: httpx.Response(200, text=body)
            )
        ) as client:
            provider = OpenAICompatibleProvider("https://example.com/v1", "key", client)
            request = InferenceRequest("m", (Message("user", "hi"),), True)
            events = [event async for event in provider.stream(request)]
            assert [(event.kind, event.content) for event in events] == [
                ("content", "hello"),
                ("content", " world"),
                ("done", ""),
            ]
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda request: httpx.Response(200, text='data: {"choices": []}\n\n')
            )
        ) as client:
            provider = OpenAICompatibleProvider("https://example.com/v1", "key", client)
            with pytest.raises(ProviderUnavailable):
                _ = [event async for event in provider.stream(request)]

    asyncio.run(run())


@pytest.mark.parametrize(
    "body",
    [
        'data: {"choices":[{"delta":{"content":"partial"}}]}\n\ndata: [DONE]\n\n',
        'data: {"choices":[{"delta":{},"finish_reason":"length"}]}\n\ndata: [DONE]\n\n',
        'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\ndata: {"choices":[{"delta":{"content":"late"}}]}\n\ndata: [DONE]\n\n',
        'data: {"choices":\n\n',
    ],
)
def test_stream_rejects_truncation_and_malformed_events(body: str) -> None:
    async def run() -> None:
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda request: httpx.Response(200, text=body)
            )
        ) as client:
            provider = OpenAICompatibleProvider("https://example.com/v1", "key", client)
            with pytest.raises(ProviderUnavailable):
                _ = [
                    event
                    async for event in provider.stream(
                        InferenceRequest("m", (Message("user", "hi"),), True)
                    )
                ]

    asyncio.run(run())
