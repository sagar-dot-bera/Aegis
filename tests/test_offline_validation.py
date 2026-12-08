"""Deterministic regression checks for fail-closed behavior and simulated cost."""

import asyncio
from collections.abc import AsyncGenerator
from contextlib import aclosing
from decimal import Decimal
from pathlib import Path

import pytest

from aegis.adapters.horizon import HorizonDetector
from aegis.adapters.switchyard_router import SwitchyardRouter
from aegis.adapters.vault import MemoryVault
from aegis.application.guarded_execution import GuardedExecutor
from aegis.application.parallel_analysis import ParallelAnalysis
from aegis.application.privacy import (
    PrivacyError,
    PrivacyProcessor,
    Rule,
    combine_rules,
)
from aegis.application.routing import (
    ModelRegistry,
    ProviderUnavailable,
    RegisteredModel,
    RoutingError,
    RoutingService,
)
from aegis.application.telemetry import Telemetry
from aegis.domain.contracts import (
    EntitySpan,
    InferenceRequest,
    InferenceResponse,
    Message,
    PrivacyAction,
    RequestContext,
    StreamEvent,
    Usage,
)

SECRET = "synthetic-fixture-value"
CONTEXT = RequestContext("validation-1", "offline", "fixture-user", "session")
DESTINATIONS = frozenset({"local", "other"})


class FixtureDetector:
    def __init__(self, mode: str = "normal") -> None:
        self.mode = mode
        self.cancelled = asyncio.Event()

    async def detect(self, text: str) -> tuple[EntitySpan, ...]:
        if self.mode == "failure":
            raise RuntimeError(SECRET)
        if self.mode == "timeout":
            try:
                await asyncio.Future()
            finally:
                self.cancelled.set()
        if SECRET not in text:
            return ()
        start = text.index(SECRET)
        return (EntitySpan(start, start + len(SECRET), "PASSWORD", 1.0),)


class RecordingProvider:
    def __init__(self, pause: bool = False) -> None:
        self.received: list[InferenceRequest] = []
        self.started = asyncio.Event()
        self.pause = pause

    async def infer(self, request: InferenceRequest) -> InferenceResponse:
        self.received.append(request)
        self.started.set()
        if self.pause:
            await asyncio.Future()
        return InferenceResponse(
            request.model, request.messages[-1].content, Usage(1200, 500)
        )

    async def stream(self, request: InferenceRequest) -> AsyncGenerator[StreamEvent]:
        self.received.append(request)
        yield StreamEvent("content", request.messages[-1].content)
        yield StreamEvent("done", usage=Usage(1200, 500))


def fixture_request(stream: bool = False) -> InferenceRequest:
    return InferenceRequest("fixture", (Message("user", SECRET),), stream)


def registry(
    *providers: tuple[str, RecordingProvider, Decimal | None],
) -> ModelRegistry:
    return ModelRegistry(
        tuple(
            RegisteredModel(
                "fixture",
                dest,
                f"upstream-{dest}",
                Decimal(0),
                Decimal(0),
                provider,
                streaming=True,
                input_cost_per_million=input_cost,
                output_cost_per_million=Decimal("4.3"),
            )
            for dest, provider, input_cost in providers
        )
    )


@pytest.mark.parametrize(
    "action, replacement",
    [
        (PrivacyAction.BLOCK, None),
        (PrivacyAction.REDACT, "[REDACTED]"),
        (PrivacyAction.TOKENIZE, "<AEGIS_"),
        (PrivacyAction.LOCAL_ONLY, SECRET),
    ],
)
@pytest.mark.parametrize("stream", [False, True])
def test_recorded_policy_payloads(action, replacement, stream) -> None:
    async def run() -> None:
        vault = MemoryVault()
        local, other = RecordingProvider(), RecordingProvider()
        processor = PrivacyProcessor((FixtureDetector(),), vault)
        policy = combine_rules((Rule(action, DESTINATIONS),), frozenset({"local"}))
        service = RoutingService(
            registry(("local", local, None), ("other", other, None)),
            GuardedExecutor(processor, vault),
        )
        request = fixture_request(stream)

        async def execute() -> str:
            if not stream:
                return (await service.infer(CONTEXT, request, policy)).content
            return "".join(
                [
                    event.content
                    async for event in service.stream(CONTEXT, request, policy)
                ]
            )

        if replacement is None:
            with pytest.raises(RoutingError):
                await execute()
            assert not local.received and not other.received
            return
        response = await execute()
        assert len(local.received) == 1 and not other.received
        outbound = local.received[0].messages[0].content
        assert replacement in outbound
        if action is PrivacyAction.TOKENIZE:
            assert response == SECRET and SECRET not in outbound
            assert await vault.restore(CONTEXT, outbound) is None
        if action is PrivacyAction.REDACT:
            assert response == "[REDACTED]" and SECRET not in outbound

    asyncio.run(run())


@pytest.mark.parametrize("stream", [False, True])
def test_retries_use_the_same_prepared_messages(stream: bool) -> None:
    class CountingDetector(FixtureDetector):
        calls = 0

        async def detect(self, text: str) -> tuple[EntitySpan, ...]:
            self.calls += 1
            return await super().detect(text)

    class RetryProvider(RecordingProvider):
        async def infer(self, request: InferenceRequest) -> InferenceResponse:
            if not self.received:
                self.received.append(request)
                raise ProviderUnavailable(retry_after=0)
            return await super().infer(request)

        async def stream(
            self, request: InferenceRequest
        ) -> AsyncGenerator[StreamEvent]:
            if not self.received:
                self.received.append(request)
                raise ProviderUnavailable(retry_after=0)
            async for event in super().stream(request):
                yield event

    async def run() -> None:
        vault = MemoryVault()
        detector, provider = CountingDetector(), RetryProvider()
        executor = GuardedExecutor(PrivacyProcessor((detector,), vault), vault)
        service = RoutingService(
            registry(("local", provider, None)), executor, retries=1
        )
        policy = combine_rules(
            (Rule(PrivacyAction.TOKENIZE, DESTINATIONS),), DESTINATIONS
        )
        request = fixture_request(stream)
        if stream:
            response = "".join(
                [
                    event.content
                    async for event in service.stream(CONTEXT, request, policy)
                ]
            )
        else:
            response = (await service.infer(CONTEXT, request, policy)).content
        first, second = provider.received
        token = first.messages[0].content
        assert first == second and detector.calls == 1
        assert token.startswith("<AEGIS_") and SECRET not in token
        assert response == SECRET and await vault.restore(CONTEXT, token) is None

    asyncio.run(run())


@pytest.mark.parametrize(
    "mode, failure", [("timeout", RoutingError), ("failure", PrivacyError)]
)
@pytest.mark.parametrize("stream", [False, True])
def test_detector_failure_or_timeout_never_transmits(mode, failure, stream) -> None:
    async def run() -> None:
        detector = FixtureDetector(mode)
        vault = MemoryVault()
        provider = RecordingProvider()
        service = RoutingService(
            registry(("local", provider, None)),
            GuardedExecutor(PrivacyProcessor((detector,), vault), vault),
            timeout=0.05,
        )
        policy = combine_rules(
            (Rule(PrivacyAction.REDACT, DESTINATIONS),), DESTINATIONS
        )
        with pytest.raises(failure) as caught:
            if stream:
                await anext(service.stream(CONTEXT, fixture_request(True), policy))
            else:
                await service.infer(CONTEXT, fixture_request(), policy)
        assert not provider.received and SECRET not in str(caught.value)
        if mode == "timeout":
            assert detector.cancelled.is_set()

    asyncio.run(run())


def test_prepared_context_isolation_and_direct_cancellation_cleanup() -> None:
    async def run() -> None:
        vault = MemoryVault()
        executor = GuardedExecutor(PrivacyProcessor((FixtureDetector(),), vault), vault)
        policy = combine_rules(
            (Rule(PrivacyAction.TOKENIZE, DESTINATIONS),), DESTINATIONS
        )
        prepared = await executor.prepare(CONTEXT, fixture_request(), policy)
        different_session = RequestContext(
            CONTEXT.request_id, CONTEXT.application_id, CONTEXT.user_id, "other-session"
        )
        provider = RecordingProvider()
        with pytest.raises(PrivacyError):
            await executor.execute(
                different_session, prepared, policy, "local", provider
            )
        assert not provider.received
        await executor.clear_request(CONTEXT)

        paused = RecordingProvider(pause=True)
        task = asyncio.create_task(
            executor.execute(CONTEXT, fixture_request(), policy, "local", paused)
        )
        await asyncio.wait_for(paused.started.wait(), 2)
        token = paused.received[0].messages[0].content
        assert await vault.restore(CONTEXT, token) == SECRET
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert await vault.restore(CONTEXT, token) is None

    asyncio.run(run())


@pytest.mark.parametrize("stream", [False, True])
def test_direct_execution_releases_mappings_on_exit(stream: bool) -> None:
    async def run() -> None:
        vault = MemoryVault()
        executor = GuardedExecutor(PrivacyProcessor((FixtureDetector(),), vault), vault)
        provider = RecordingProvider()
        policy = combine_rules(
            (Rule(PrivacyAction.TOKENIZE, DESTINATIONS),), DESTINATIONS
        )
        request = fixture_request(stream)
        if stream:
            async with aclosing(
                executor.stream(CONTEXT, request, policy, "local", provider)
            ) as events:
                assert (await anext(events)).content == SECRET
        else:
            assert (
                await executor.execute(CONTEXT, request, policy, "local", provider)
            ).content == SECRET
        token = provider.received[0].messages[0].content
        assert await vault.restore(CONTEXT, token) is None

    asyncio.run(run())


@pytest.mark.parametrize("stream", [False, True])
def test_decimal_usage_arithmetic_and_unknown_pricing(stream) -> None:
    async def run() -> None:
        vault = MemoryVault()
        known, unknown = RecordingProvider(), RecordingProvider()
        metrics = Telemetry()
        service = RoutingService(
            registry(("other", known, Decimal("1.25")), ("local", unknown, None)),
            GuardedExecutor(PrivacyProcessor((FixtureDetector(),), vault), vault),
            cost_mode="token_estimate",
            telemetry=metrics,
        )
        policy = combine_rules(
            (Rule(PrivacyAction.REDACT, DESTINATIONS),), DESTINATIONS
        )
        request = fixture_request(stream)
        if stream:
            assert [
                event.kind async for event in service.stream(CONTEXT, request, policy)
            ] == ["content", "done"]
        else:
            await service.infer(CONTEXT, request, policy)
        assert len(known.received) == 1 and not unknown.received
        # 1,200 × 1.25 + 500 × 4.30 per million; prices are synthetic, not billed cost.
        assert metrics.estimated_cost == Decimal("0.00365")
        assert metrics.costed_requests == 1

    asyncio.run(run())


def test_invalid_label_mapping_is_rejected_before_onnx(
    tmp_path: Path, monkeypatch
) -> None:
    import hashlib

    from aegis.adapters import horizon

    artifact = b'{"id2label":{"0":"O","2":"PERSON"}}'
    (tmp_path / "config.json").write_bytes(artifact)
    monkeypatch.setattr(
        horizon, "CHECKSUMS", {"config.json": hashlib.sha256(artifact).hexdigest()}
    )
    with pytest.raises(ValueError, match="Unsupported detector labels"):
        HorizonDetector(tmp_path)


@pytest.mark.parametrize("classifier_raises", [True, False])
def test_classifier_fallback_keeps_strongest_privacy_restrictions(
    classifier_raises: bool,
) -> None:
    class OverlapDetector(FixtureDetector):
        async def detect(self, text: str) -> tuple[EntitySpan, ...]:
            (span,) = await super().detect(text)
            return (span, EntitySpan(span.start + 1, span.end, "CONFIDENTIAL", 1.0))

    class BrokenClassifier:
        async def classify(self, text: str) -> float:
            if classifier_raises:
                raise RuntimeError("Fixture classifier unavailable")
            return float("nan")

    async def run() -> None:
        local_weak, local_strong, other = (RecordingProvider() for _ in range(3))
        candidates = ModelRegistry(
            (
                RegisteredModel(
                    "fixture", "local", "weak", Decimal(0), Decimal(0), local_weak
                ),
                RegisteredModel(
                    "fixture",
                    "local",
                    "strong",
                    Decimal(1),
                    Decimal(1),
                    local_strong,
                    tier="capable",
                ),
                RegisteredModel(
                    "fixture",
                    "other",
                    "foreign",
                    Decimal(0),
                    Decimal(0),
                    other,
                    tier="capable",
                ),
            )
        )
        vault = MemoryVault()
        processor = PrivacyProcessor((OverlapDetector(),), vault)
        service = RoutingService(
            candidates,
            GuardedExecutor(processor, vault),
            analysis=ParallelAnalysis(processor, BrokenClassifier()),
            tier_router=SwitchyardRouter(),
        )
        policy = combine_rules(
            (Rule(PrivacyAction.TOKENIZE, DESTINATIONS),),
            frozenset({"local"}),
            (
                ("PASSWORD", PrivacyAction.REDACT),
                ("CONFIDENTIAL", PrivacyAction.LOCAL_ONLY),
            ),
        )
        result = await service.infer(CONTEXT, fixture_request(), policy)
        assert result.content == "[REDACTED]"
        assert local_strong.received[0].messages == (Message("user", "[REDACTED]"),)
        assert not local_weak.received and not other.received

    asyncio.run(run())
