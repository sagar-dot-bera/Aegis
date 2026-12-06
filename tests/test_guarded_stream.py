import asyncio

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
    Message,
    PrivacyAction,
    RequestContext,
    StreamEvent,
)


def test_stream_sanitizes_and_restores_split_placeholder() -> None:
    class Provider:
        calls = 0

        async def stream(self, request):
            self.calls += 1
            token = request.messages[0].content
            assert "alice@example.com" not in token
            yield StreamEvent("content", token[:12])
            yield StreamEvent("content", token[12:])
            yield StreamEvent("done")

    async def run() -> None:
        vault = MemoryVault()
        executor = GuardedExecutor(PrivacyProcessor((PatternDetector(),), vault), vault)
        provider = Provider()
        request = InferenceRequest("m", (Message("user", "alice@example.com"),), True)
        policy = combine_rules(
            (Rule(PrivacyAction.TOKENIZE, frozenset({"allowed"})),), frozenset()
        )
        events = [
            event
            async for event in executor.stream(
                RequestContext("r", "app"), request, policy, "allowed", provider
            )
        ]
        assert "".join(event.content for event in events) == "alice@example.com"
        assert events[-1].kind == "done"
        with pytest.raises(PrivacyError):
            _ = [
                event
                async for event in executor.stream(
                    RequestContext("r2", "app"), request, policy, "forbidden", provider
                )
            ]
        assert provider.calls == 1

    asyncio.run(run())
