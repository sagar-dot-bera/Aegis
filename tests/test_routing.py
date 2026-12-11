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
    ProviderUnavailable,
    RegisteredModel,
    RoutingError,
    RoutingService,
    rank_for_workload,
)
from aegis.application.telemetry import Telemetry
from aegis.domain.contracts import (
    InferenceRequest,
    InferenceResponse,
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


def test_adapter_accepts_length_limited_response_with_missing_usage() -> None:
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
            result = await provider.infer(
                InferenceRequest("m", (Message("user", "hello"),))
            )
            assert result.finish_reason == "length"
            assert result.content == "partial"
            assert result.usage is None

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


def test_preparation_is_reused_across_fallback_attempts() -> None:
    class Detector:
        calls = 0

        async def detect(self, text: str) -> tuple:
            self.calls += 1
            return ()

    class Provider:
        def __init__(self, fail: bool) -> None:
            self.fail = fail

        async def infer(self, request):
            if self.fail:
                raise ProviderUnavailable()
            return InferenceResponse("m", "ok")

    async def run() -> None:
        detector = Detector()
        vault = MemoryVault()
        first, second = Provider(True), Provider(False)
        service = RoutingService(
            ModelRegistry(
                (
                    RegisteredModel("m", "one", "a", Decimal(0), Decimal(0), first),
                    RegisteredModel("m", "two", "b", Decimal(1), Decimal(0), second),
                )
            ),
            GuardedExecutor(PrivacyProcessor((detector,), vault), vault),
        )
        policy = combine_rules(
            (Rule(PrivacyAction.ALLOW, frozenset({"one", "two"})),), frozenset()
        )
        assert (
            await service.infer(
                RequestContext("r", "app"),
                InferenceRequest("m", (Message("user", "hello"),)),
                policy,
            )
        ).content == "ok"
        assert detector.calls == 1

    asyncio.run(run())


def test_workload_cost_ranking_and_context_limit() -> None:
    class Provider:
        pass

    provider = Provider()
    models = (
        RegisteredModel(
            "m",
            "input-cheap",
            "a",
            Decimal(0),
            Decimal(0),
            provider,
            input_cost_per_million=Decimal(1),
            output_cost_per_million=Decimal(10),
        ),
        RegisteredModel(
            "m",
            "output-cheap",
            "b",
            Decimal(0),
            Decimal(0),
            provider,
            input_cost_per_million=Decimal(10),
            output_cost_per_million=Decimal(1),
        ),
        RegisteredModel("m", "unknown", "c", Decimal(0), Decimal(0), provider),
        RegisteredModel(
            "m",
            "small",
            "d",
            Decimal(0),
            Decimal(0),
            provider,
            input_cost_per_million=Decimal(0),
            output_cost_per_million=Decimal(0),
            context_window=20,
        ),
    )
    request = InferenceRequest("m", (Message("user", "x" * 100),))
    assert [m.destination for m in rank_for_workload(models, request, 1)] == [
        "input-cheap",
        "output-cheap",
        "unknown",
    ]
    assert [m.destination for m in rank_for_workload(models, request, 1000)] == [
        "output-cheap",
        "input-cheap",
        "unknown",
    ]


@pytest.mark.parametrize("stream", [False, True])
def test_context_limit_applies_in_price_weight_mode(stream: bool) -> None:
    class Provider:
        def __init__(self):
            self.calls = 0

        async def infer(self, request):
            self.calls += 1
            return InferenceResponse("m", "ok")

        async def stream(self, request):
            from aegis.domain.contracts import StreamEvent

            self.calls += 1
            yield StreamEvent("done")

    async def run() -> None:
        small, large = Provider(), Provider()
        models = (
            RegisteredModel(
                "m",
                "small",
                "s",
                Decimal(0),
                Decimal(0),
                small,
                streaming=True,
                context_window=20,
            ),
            RegisteredModel(
                "m",
                "large",
                "l",
                Decimal(1),
                Decimal(1),
                large,
                streaming=True,
                context_window=1000,
            ),
        )
        vault = MemoryVault()
        service = RoutingService(
            ModelRegistry(models),
            GuardedExecutor(PrivacyProcessor((PatternDetector(),), vault), vault),
            estimated_output_tokens=10,
        )
        policy = combine_rules(
            (Rule(PrivacyAction.ALLOW, frozenset({"small", "large"})),), frozenset()
        )
        request = InferenceRequest("m", (Message("user", "hello"),), stream)
        if stream:
            assert [
                event.kind
                async for event in service.stream(
                    RequestContext("r", "a"), request, policy
                )
            ] == ["done"]
        else:
            assert (
                await service.infer(RequestContext("r", "a"), request, policy)
            ).content == "ok"
        assert small.calls == 0
        assert large.calls == 1

    asyncio.run(run())


def test_local_entity_rule_blocks_cloud_even_on_fallback() -> None:
    class Provider:
        def __init__(self, fail):
            self.fail = fail
            self.calls = 0

        async def infer(self, request):
            self.calls += 1
            if self.fail:
                raise ProviderUnavailable()
            return InferenceResponse("m", "ok")

    async def run():
        local, cloud = Provider(True), Provider(False)
        vault = MemoryVault()
        service = RoutingService(
            ModelRegistry(
                (
                    RegisteredModel("m", "local", "a", Decimal(0), Decimal(0), local),
                    RegisteredModel("m", "cloud", "b", Decimal(1), Decimal(0), cloud),
                )
            ),
            GuardedExecutor(
                PrivacyProcessor((PatternDetector(("confidential",)),), vault), vault
            ),
        )
        policy = combine_rules(
            (Rule(PrivacyAction.ALLOW, frozenset({"local", "cloud"})),),
            frozenset({"local"}),
            (("CONFIDENTIAL", PrivacyAction.LOCAL_ONLY),),
        )
        with pytest.raises(RoutingError):
            await service.infer(
                RequestContext("r", "app"),
                InferenceRequest("m", (Message("user", "confidential"),)),
                policy,
            )
        assert local.calls == 1
        assert cloud.calls == 0

    asyncio.run(run())


@pytest.mark.parametrize(
    "status, expected_calls", [(401, 1), (400, 1), (429, 2), (503, 2)]
)
def test_retry_classifies_provider_status(status: int, expected_calls: int) -> None:
    async def run() -> None:
        calls = 0

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            return httpx.Response(status, headers={"retry-after": "0"})

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            provider = OpenAICompatibleProvider("https://example.com/v1", "key", client)
            vault = MemoryVault()
            service = RoutingService(
                ModelRegistry(
                    (RegisteredModel("m", "d", "m", Decimal(0), Decimal(0), provider),)
                ),
                GuardedExecutor(PrivacyProcessor((PatternDetector(),), vault), vault),
                retries=1,
            )
            policy = combine_rules(
                (Rule(PrivacyAction.ALLOW, frozenset({"d"})),), frozenset()
            )
            with pytest.raises(RoutingError):
                await service.infer(
                    RequestContext("r", "app"),
                    InferenceRequest("m", (Message("user", "hello"),)),
                    policy,
                )
            assert calls == expected_calls

    asyncio.run(run())


def test_circuit_half_open_allows_one_probe_and_recovers_after_cancel() -> None:
    class Provider:
        def __init__(self):
            self.calls = 0
            self.started = asyncio.Event()
            self.release = asyncio.Event()

        async def infer(self, request):
            self.calls += 1
            if self.calls == 1:
                raise ProviderUnavailable()
            self.started.set()
            await self.release.wait()
            return InferenceResponse("m", "ok")

    async def run():
        provider = Provider()
        model = RegisteredModel("m", "d", "m", Decimal(0), Decimal(0), provider)
        vault = MemoryVault()
        service = RoutingService(
            ModelRegistry((model,)),
            GuardedExecutor(PrivacyProcessor((PatternDetector(),), vault), vault),
            circuit_failures=1,
            circuit_reset_seconds=60,
        )
        policy = combine_rules(
            (Rule(PrivacyAction.ALLOW, frozenset({"d"})),), frozenset()
        )
        request = InferenceRequest("m", (Message("user", "hello"),))
        with pytest.raises(RoutingError):
            await service.infer(RequestContext("one", "app"), request, policy)
        service._circuits[service._model_key(model)] = (1, 0.001)
        probe = asyncio.create_task(
            service.infer(RequestContext("two", "app"), request, policy)
        )
        await provider.started.wait()
        with pytest.raises(RoutingError):
            await service.infer(RequestContext("three", "app"), request, policy)
        assert provider.calls == 2
        probe.cancel()
        with pytest.raises(asyncio.CancelledError):
            await probe
        provider.release.set()
        assert (
            await service.infer(RequestContext("four", "app"), request, policy)
        ).content == "ok"
        assert not service._circuits

    asyncio.run(run())
