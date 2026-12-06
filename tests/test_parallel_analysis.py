import asyncio

import pytest

from aegis.adapters.presidio_detection import PresidioDetector
from aegis.adapters.vault import MemoryVault
from aegis.application.parallel_analysis import ParallelAnalysis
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
)


def test_presidio_normalization_maps_back_to_original() -> None:
    async def run() -> None:
        text = "email ａｌｉｃｅ@example.com"
        spans = await PresidioDetector().detect(text)
        assert any(
            text[span.start : span.end] == "ａｌｉｃｅ@example.com" for span in spans
        )

    asyncio.run(run())


def test_parallel_join_and_failure_policy() -> None:
    async def run() -> None:
        entered = asyncio.Event()

        class Detector:
            async def detect(self, text: str) -> tuple:
                entered.set()
                await asyncio.sleep(0)
                return ()

        class Classifier:
            async def classify(self, text: str) -> float:
                await entered.wait()
                return 0.7

        service = ParallelAnalysis(
            PrivacyProcessor((Detector(),), MemoryVault()), Classifier()
        )
        policy = combine_rules(
            (Rule(PrivacyAction.ALLOW, frozenset({"local"})),), frozenset({"local"})
        )
        request = InferenceRequest("auto", (Message("user", "hello"),))
        assert (
            await asyncio.wait_for(
                service.analyze(RequestContext("r", "a"), request, policy), 1
            )
        ).strong_probability == 0.7
        with pytest.raises(PrivacyError):
            await service.analyze(
                RequestContext("r", "a"), request, combine_rules((), frozenset())
            )

    asyncio.run(run())
