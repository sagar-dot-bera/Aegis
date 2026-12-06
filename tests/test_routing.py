import asyncio
from decimal import Decimal

import httpx
import pytest

from aegis.adapters.detection import PatternDetector
from aegis.adapters.openai_provider import OpenAICompatibleProvider
from aegis.adapters.vault import MemoryVault
from aegis.application.guarded_execution import GuardedExecutor
from aegis.application.privacy import PrivacyProcessor, Rule, combine_rules
from aegis.application.routing import (
    ModelRegistry,
    RegisteredModel,
    RoutingError,
    RoutingService,
)
from aegis.application.telemetry import Telemetry
from aegis.domain.contracts import (
    InferenceRequest,
    Message,
    PrivacyAction,
    RequestContext,
)


def test_authorized_fallback_and_sanitization() -> None:
    async def run() -> None:
        calls: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            calls.append(request.url.host)
            assert b"alice@example.com" not in request.content
            if request.url.host == "first.example":
                return httpx.Response(503)
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": "ok"}}],
                    "usage": {"prompt_tokens": 5, "completion_tokens": 1},
                },
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            first = OpenAICompatibleProvider("https://first.example/v1", "key", client)
            second = OpenAICompatibleProvider(
                "https://second.example/v1", "key", client
            )
            blocked = OpenAICompatibleProvider(
                "https://blocked.example/v1", "key", client
            )
            registry = ModelRegistry(
                (
                    RegisteredModel(
                        "auto", "first", "a", Decimal(1), Decimal(1), first
                    ),
                    RegisteredModel(
                        "auto",
                        "second",
                        "b",
                        Decimal(2),
                        Decimal(2),
                        second,
                        input_cost_per_million=Decimal(3),
                        output_cost_per_million=Decimal(5),
                    ),
                    RegisteredModel(
                        "auto", "blocked", "c", Decimal(0), Decimal(0), blocked
                    ),
                )
            )
            vault = MemoryVault()
            telemetry = Telemetry()
            service = RoutingService(
                registry,
                GuardedExecutor(PrivacyProcessor((PatternDetector(),), vault), vault),
                telemetry=telemetry,
            )
            policy = combine_rules(
                (Rule(PrivacyAction.REDACT, frozenset({"first", "second"})),),
                frozenset(),
            )
            response = await service.infer(
                RequestContext("r", "app"),
                InferenceRequest("auto", (Message("user", "alice@example.com"),)),
                policy,
            )
            assert response.content == "ok"
            assert response.model == "auto"
            assert calls == ["first.example", "second.example"]
            assert telemetry.estimated_cost == Decimal("0.00002")
            assert telemetry.costed_requests == 1
            with pytest.raises(RoutingError):
                await service.infer(
                    RequestContext("r", "app"),
                    InferenceRequest("unknown", (Message("user", "hello"),)),
                    policy,
                )

    asyncio.run(run())


def test_adapter_rejects_insecure_url() -> None:
    async def run() -> None:
        async with httpx.AsyncClient() as client:
            with pytest.raises(ValueError):
                OpenAICompatibleProvider("http://example.com/v1", "key", client)

    asyncio.run(run())


def test_adapter_rejects_truncated_response() -> None:
    from aegis.application.routing import ProviderUnavailable

    async def run() -> None:
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda request: httpx.Response(
                    200,
                    json={
                        "choices": [
                            {
                                "message": {"content": "partial"},
                                "finish_reason": "length",
                            }
                        ]
                    },
                )
            )
        ) as client:
            provider = OpenAICompatibleProvider("https://example.com/v1", "key", client)
            with pytest.raises(ProviderUnavailable):
                await provider.infer(InferenceRequest("m", (Message("user", "hello"),)))

    asyncio.run(run())


def test_routing_filters_models_by_message_role() -> None:
    async def run() -> None:
        calls: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            calls.append(request.url.host or "")
            return httpx.Response(
                200, json={"choices": [{"message": {"content": "ok"}}]}
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            first = OpenAICompatibleProvider("https://first.example/v1", "key", client)
            second = OpenAICompatibleProvider(
                "https://second.example/v1", "key", client
            )
            registry = ModelRegistry(
                (
                    RegisteredModel(
                        "auto",
                        "first",
                        "a",
                        Decimal(0),
                        Decimal(0),
                        first,
                        supported_roles=frozenset({"user"}),
                    ),
                    RegisteredModel(
                        "auto", "second", "b", Decimal(1), Decimal(1), second
                    ),
                )
            )
            vault = MemoryVault()
            service = RoutingService(
                registry,
                GuardedExecutor(PrivacyProcessor((PatternDetector(),), vault), vault),
            )
            policy = combine_rules(
                (Rule(PrivacyAction.REDACT, frozenset({"first", "second"})),),
                frozenset(),
            )
            await service.infer(
                RequestContext("r", "a"),
                InferenceRequest(
                    "auto", (Message("system", "instruction"), Message("user", "hello"))
                ),
                policy,
            )
            assert calls == ["second.example"]
            private_policy = combine_rules(
                (Rule(PrivacyAction.REDACT, frozenset({"first"})),), frozenset()
            )
            with pytest.raises(RoutingError):
                await service.infer(
                    RequestContext("r2", "a"),
                    InferenceRequest("auto", (Message("system", "instruction"),)),
                    private_policy,
                )
            assert calls == ["second.example"]

    asyncio.run(run())
