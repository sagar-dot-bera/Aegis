import asyncio

import pytest

from aegis.adapters.presidio_detection import PresidioDetector
from aegis.adapters.vault import MemoryVault
from aegis.application.parallel_analysis import ComplexityDistribution, ParallelAnalysis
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


def test_normalization_preserves_composed_and_expanded_offsets() -> None:
    from aegis.adapters.presidio_detection import normalize_with_offsets

    text = "e\u0301 ﬃ \u1100\u1161\u11a8"
    normalized, offsets = normalize_with_offsets(text)
    assert normalized == "é ffi 각"
    assert text[offsets[0][0] : offsets[0][1]] == "e\u0301"
    assert all(text[start:end] == "ﬃ" for start, end in offsets[2:5])
    assert text[offsets[-1][0] : offsets[-1][1]] == "\u1100\u1161\u11a8"


def test_presidio_detects_zero_width_obfuscated_email() -> None:
    async def run() -> None:
        text = "contact alice\u200b@example.com"
        spans = await PresidioDetector().detect(text)
        assert any(
            text[span.start : span.end] == "alice\u200b@example.com" for span in spans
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


def test_privacy_failure_cancels_classifier() -> None:
    async def run() -> None:
        cancelled = asyncio.Event()

        class Detector:
            async def detect(self, text: str) -> tuple:
                await asyncio.sleep(0)
                raise ValueError("failed")

        class Classifier:
            async def classify(self, text: str) -> float:
                try:
                    await asyncio.Event().wait()
                finally:
                    cancelled.set()
                return 0.0

        service = ParallelAnalysis(
            PrivacyProcessor((Detector(),), MemoryVault()), Classifier()
        )
        policy = combine_rules(
            (Rule(PrivacyAction.ALLOW, frozenset({"local"})),), frozenset()
        )
        with pytest.raises(PrivacyError):
            await asyncio.wait_for(
                service.analyze(
                    RequestContext("r", "a"),
                    InferenceRequest("m", (Message("user", "hello"),)),
                    policy,
                ),
                1,
            )
        assert cancelled.is_set()

    asyncio.run(run())


def test_distribution_uncertainty_uses_conservative_fallback() -> None:
    class Detector:
        async def detect(self, text):
            return ()

    class Classifier:
        async def classify(self, text):
            return 0.1

        async def classify_distribution(self, text):
            return ComplexityDistribution(0.34, 0.33, 0.33)

    async def run():
        service = ParallelAnalysis(
            PrivacyProcessor((Detector(),), MemoryVault()), Classifier()
        )
        policy = combine_rules(
            (Rule(PrivacyAction.ALLOW, frozenset({"local"})),), frozenset()
        )
        result = await service.analyze(
            RequestContext("r", "a"),
            InferenceRequest("m", (Message("user", "hello"),)),
            policy,
        )
        assert result.strong_probability is None
        assert result.distribution is not None and result.distribution.moderate == 0.33

    asyncio.run(run())
    with pytest.raises(ValueError):
        ComplexityDistribution(float("nan"), 0, 1)


@pytest.mark.parametrize("score", [float("nan"), float("inf"), -0.1, 1.1])
def test_invalid_legacy_classifier_score_uses_fallback(score: float) -> None:
    class Detector:
        async def detect(self, text):
            return ()

    class Classifier:
        async def classify(self, text):
            return score

    async def run():
        service = ParallelAnalysis(
            PrivacyProcessor((Detector(),), MemoryVault()), Classifier()
        )
        policy = combine_rules(
            (Rule(PrivacyAction.ALLOW, frozenset({"local"})),), frozenset()
        )
        result = await service.analyze(
            RequestContext("r", "a"),
            InferenceRequest("m", (Message("user", "hello"),)),
            policy,
        )
        assert result.strong_probability is None

    asyncio.run(run())
