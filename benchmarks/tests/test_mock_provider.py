"""Verify the fixture and production HTTP adapter agree on offline outcomes."""

import asyncio

import httpx
import pytest

from aegis.adapters.openai_provider import OpenAICompatibleProvider
from aegis.application.routing import ProviderUnavailable
from aegis.domain.contracts import InferenceRequest, Message, Usage
from benchmarks.mocks.provider import create_mock


@pytest.mark.parametrize(
    "model, retryable",
    [
        ("failure", True),
        ("rate_limit", True),
        ("permanent", False),
    ],
)
def test_recording_http_mock_errors(model, retryable):
    async def run():
        fixture = create_mock(delay=0, record=True)
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=fixture)
        ) as client:
            adapter = OpenAICompatibleProvider(
                "https://offline.invalid/v1", "fixture", client
            )
            with pytest.raises(ProviderUnavailable) as caught:
                await adapter.infer(
                    InferenceRequest(model, (Message("user", "synthetic"),))
                )
            assert caught.value.retryable is retryable
            if model == "rate_limit":
                assert caught.value.retry_after == 0
        assert len(fixture.state.requests) == 1
        assert fixture.state.requests[0]["messages"] == [
            {"role": "user", "content": "synthetic"}
        ]

    asyncio.run(run())


def test_recording_http_mock_timeout_and_interrupted_stream():
    async def run():
        fixture = create_mock(delay=0, timeout_delay=2, record=True, tokens=(1200, 500))
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=fixture)
        ) as client:
            adapter = OpenAICompatibleProvider(
                "https://offline.invalid/v1", "fixture", client, stream_usage=True
            )
            messages = (Message("user", "synthetic"),)
            with pytest.raises(TimeoutError):
                await asyncio.wait_for(
                    adapter.infer(InferenceRequest("timeout", messages)), 0.05
                )
            stream = adapter.stream(InferenceRequest("interrupted", messages, True))
            assert (await anext(stream)).content == "Benchmark "
            with pytest.raises(ProviderUnavailable, match="stream failed"):
                await anext(stream)
            events = [
                event
                async for event in adapter.stream(
                    InferenceRequest("mock-small", messages, True)
                )
            ]
            assert events[-1].usage == Usage(1200, 500)
        assert [entry["model"] for entry in fixture.state.requests] == [
            "timeout",
            "interrupted",
            "mock-small",
        ]

    asyncio.run(run())
