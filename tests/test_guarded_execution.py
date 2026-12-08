import asyncio
from dataclasses import replace

import pytest

from aegis.adapters.detection import PatternDetector
from aegis.adapters.vault import MemoryVault
from aegis.application.guarded_execution import GuardedExecutor
from aegis.application.privacy import (
    PrivacyError,
    PrivacyProcessor,
    Rule,
    combine_rules,
)
from aegis.domain.contracts import (
    InferenceRequest,
    InferenceResponse,
    Message,
    PrivacyAction,
    RequestContext,
)


def test_provider_receives_only_sanitized_payload_and_response_is_restored() -> None:
    class Provider:
        received: InferenceRequest | None = None

        async def infer(self, request: InferenceRequest) -> InferenceResponse:
            self.received = request
            return InferenceResponse("model", request.messages[0].content)

    async def run() -> None:
        vault = MemoryVault()
        executor = GuardedExecutor(PrivacyProcessor((PatternDetector(),), vault), vault)
        policy = combine_rules(
            (Rule(PrivacyAction.TOKENIZE, frozenset({"private"})),),
            frozenset({"private"}),
        )
        provider = Provider()
        request = InferenceRequest("model", (Message("user", "alice@example.com"),))
        result = await executor.execute(
            RequestContext("r", "app"), request, policy, "private", provider
        )  # type: ignore[arg-type]
        assert provider.received is not None
        assert "alice@example.com" not in provider.received.messages[0].content
        assert result.content == "alice@example.com"
        with pytest.raises(PrivacyError):
            await executor.execute(
                RequestContext("r2", "app"), request, policy, "cloud", provider
            )  # type: ignore[arg-type]

    asyncio.run(run())


def test_failed_detector_prevents_provider_call() -> None:
    class BrokenDetector:
        async def detect(self, text: str) -> tuple:
            raise RuntimeError("failure")

    class Provider:
        async def infer(self, request: InferenceRequest) -> InferenceResponse:
            pytest.fail("provider must not be called")

    async def run() -> None:
        vault = MemoryVault()
        executor = GuardedExecutor(PrivacyProcessor((BrokenDetector(),), vault), vault)
        policy = combine_rules(
            (Rule(PrivacyAction.ALLOW, frozenset({"private"})),), frozenset({"private"})
        )
        with pytest.raises(PrivacyError):
            await executor.execute(
                RequestContext("r", "a"),
                InferenceRequest("m", (Message("user", "secret"),)),
                policy,
                "private",
                Provider(),
            )  # type: ignore[arg-type]

    asyncio.run(run())


def test_modified_prepared_payload_is_rejected() -> None:
    class Provider:
        async def infer(self, request: InferenceRequest) -> InferenceResponse:
            pytest.fail("modified payload must not be sent")

    async def run() -> None:
        vault = MemoryVault()
        executor = GuardedExecutor(PrivacyProcessor((PatternDetector(),), vault), vault)
        context = RequestContext("r", "app")
        policy = combine_rules(
            (Rule(PrivacyAction.REDACT, frozenset({"local"})),), frozenset()
        )
        prepared = await executor.prepare(
            context, InferenceRequest("m", (Message("user", "hello"),)), policy
        )
        modified = replace(
            prepared,
            request=replace(prepared.request, messages=(Message("user", "secret"),)),
        )
        with pytest.raises(PrivacyError):
            await executor.execute(context, modified, policy, "local", Provider())  # type: ignore[arg-type]

    asyncio.run(run())
