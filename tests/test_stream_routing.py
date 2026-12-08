import asyncio
from decimal import Decimal

import pytest

from aegis.adapters.detection import PatternDetector
from aegis.adapters.vault import MemoryVault
from aegis.application.guarded_execution import GuardedExecutor
from aegis.application.privacy import PrivacyProcessor, Rule, combine_rules
from aegis.application.routing import (
    ModelRegistry,
    ProviderUnavailable,
    RegisteredModel,
    RoutingError,
    RoutingService,
)
from aegis.domain.contracts import (
    InferenceRequest,
    Message,
    PrivacyAction,
    RequestContext,
    StreamEvent,
)


def test_stream_fallback_only_before_output_and_privacy() -> None:
    class Provider:
        def __init__(self, mode):
            self.mode = mode
            self.calls = 0

        async def stream(self, request):
            self.calls += 1
            assert "alice@example.com" not in request.messages[0].content
            if self.mode == "fail":
                raise ProviderUnavailable()
            yield StreamEvent("content", "hello")
            if self.mode == "interrupt":
                raise ProviderUnavailable()
            yield StreamEvent("done")

    async def run() -> None:
        first, second, forbidden = Provider("fail"), Provider("ok"), Provider("ok")
        models = tuple(
            RegisteredModel(
                "auto", name, name, Decimal(price), Decimal(0), provider, streaming=True
            )
            for name, price, provider in (
                ("first", 1, first),
                ("second", 2, second),
                ("forbidden", 0, forbidden),
            )
        )
        vault = MemoryVault()
        service = RoutingService(
            ModelRegistry(models),
            GuardedExecutor(PrivacyProcessor((PatternDetector(),), vault), vault),
        )
        policy = combine_rules(
            (Rule(PrivacyAction.REDACT, frozenset({"first", "second"})),), frozenset()
        )
        request = InferenceRequest(
            "auto", (Message("user", "alice@example.com"),), True
        )
        events = [
            event
            async for event in service.stream(RequestContext("r", "a"), request, policy)
        ]
        assert [event.kind for event in events] == ["content", "done"]
        assert (first.calls, second.calls, forbidden.calls) == (1, 1, 0)
        first.mode = "interrupt"
        with pytest.raises(RoutingError, match="interrupted"):
            _ = [
                event
                async for event in service.stream(
                    RequestContext("r2", "a"), request, policy
                )
            ]
        assert second.calls == 1

    asyncio.run(run())


def test_closing_stream_closes_provider_and_releases_capacity() -> None:
    class Provider:
        def __init__(self):
            self.closed = 0

        async def stream(self, request):
            try:
                yield StreamEvent("content", "hello")
                yield StreamEvent("done")
            finally:
                self.closed += 1

    async def run() -> None:
        provider = Provider()
        vault = MemoryVault()
        service = RoutingService(
            ModelRegistry(
                (
                    RegisteredModel(
                        "m", "d", "m", Decimal(0), Decimal(0), provider, streaming=True
                    ),
                )
            ),
            GuardedExecutor(PrivacyProcessor((PatternDetector(),), vault), vault),
            concurrency=1,
        )
        policy = combine_rules(
            (Rule(PrivacyAction.ALLOW, frozenset({"d"})),), frozenset()
        )
        request = InferenceRequest("m", (Message("user", "hello"),), True)
        stream = service.stream(RequestContext("r", "a"), request, policy)
        assert (await anext(stream)).content == "hello"
        await stream.aclose()
        assert provider.closed == 1
        events = await asyncio.wait_for(
            collect(service.stream(RequestContext("r2", "a"), request, policy)), 1
        )
        assert events[-1].kind == "done"

    async def collect(stream):
        return [event async for event in stream]

    asyncio.run(run())


def test_stream_timeout_closes_provider() -> None:
    class Provider:
        closed = False

        async def stream(self, request):
            try:
                await asyncio.Event().wait()
                yield StreamEvent("done")
            finally:
                self.closed = True

    async def run() -> None:
        provider = Provider()
        vault = MemoryVault()
        service = RoutingService(
            ModelRegistry(
                (
                    RegisteredModel(
                        "m", "d", "m", Decimal(0), Decimal(0), provider, streaming=True
                    ),
                )
            ),
            GuardedExecutor(PrivacyProcessor((PatternDetector(),), vault), vault),
            timeout=0.02,
        )
        policy = combine_rules(
            (Rule(PrivacyAction.ALLOW, frozenset({"d"})),), frozenset()
        )
        request = InferenceRequest("m", (Message("user", "hello"),), True)
        with pytest.raises(RoutingError, match="timed out"):
            _ = [
                event
                async for event in service.stream(
                    RequestContext("r", "a"), request, policy
                )
            ]
        assert provider.closed

    asyncio.run(run())


def test_saturated_stream_times_out_before_provider_call() -> None:
    class Provider:
        def __init__(self):
            self.calls = 0
            self.started = asyncio.Event()
            self.release = asyncio.Event()

        async def stream(self, request):
            self.calls += 1
            self.started.set()
            await self.release.wait()
            yield StreamEvent("done")

    async def run() -> None:
        provider = Provider()
        vault = MemoryVault()
        service = RoutingService(
            ModelRegistry(
                (
                    RegisteredModel(
                        "m", "d", "m", Decimal(0), Decimal(0), provider, streaming=True
                    ),
                )
            ),
            GuardedExecutor(PrivacyProcessor((PatternDetector(),), vault), vault),
            concurrency=1,
            timeout=1,
        )
        policy = combine_rules(
            (Rule(PrivacyAction.ALLOW, frozenset({"d"})),), frozenset()
        )
        request = InferenceRequest("m", (Message("user", "hello"),), True)

        async def consume(context):
            return [event async for event in service.stream(context, request, policy)]

        first = asyncio.create_task(consume(RequestContext("r1", "app")))
        await provider.started.wait()
        service._timeout = 0.05
        with pytest.raises(RoutingError, match="timed out"):
            await consume(RequestContext("r2", "app"))
        assert provider.calls == 1
        provider.release.set()
        assert (await first)[-1].kind == "done"

    asyncio.run(run())


def test_request_admission_rejects_when_full_and_recovers() -> None:
    from aegis.application.ports import AnalysisOverloaded

    class Provider:
        def __init__(self):
            self.started = asyncio.Event()
            self.release = asyncio.Event()

        async def stream(self, request):
            self.started.set()
            await self.release.wait()
            yield StreamEvent("done")

    async def run():
        provider = Provider()
        vault = MemoryVault()
        service = RoutingService(
            ModelRegistry(
                (
                    RegisteredModel(
                        "m", "d", "m", Decimal(0), Decimal(0), provider, streaming=True
                    ),
                )
            ),
            GuardedExecutor(PrivacyProcessor((PatternDetector(),), vault), vault),
            concurrency=1,
            pending_requests=0,
        )
        policy = combine_rules(
            (Rule(PrivacyAction.ALLOW, frozenset({"d"})),), frozenset()
        )
        request = InferenceRequest("m", (Message("user", "hello"),), True)

        async def consume(request_id):
            return [
                event
                async for event in service.stream(
                    RequestContext(request_id, "app"), request, policy
                )
            ]

        first = asyncio.create_task(consume("one"))
        await provider.started.wait()
        with pytest.raises(AnalysisOverloaded):
            await consume("two")
        provider.release.set()
        await first
        assert (await consume("three"))[-1].kind == "done"

    asyncio.run(run())
