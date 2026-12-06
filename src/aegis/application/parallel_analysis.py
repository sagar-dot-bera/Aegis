"""Join local classification with mandatory privacy processing before routing."""

import asyncio
from dataclasses import dataclass
from typing import Protocol

from aegis.application.privacy import EffectivePolicy, PrivacyProcessor
from aegis.domain.contracts import InferenceRequest, RequestContext


class ComplexityClassifier(Protocol):
    async def classify(self, text: str) -> float: ...


@dataclass(frozen=True, slots=True)
class AnalysisResult:
    sanitized: InferenceRequest
    strong_probability: float | None


class ParallelAnalysis:
    def __init__(
        self, privacy: PrivacyProcessor, classifier: ComplexityClassifier
    ) -> None:
        self._privacy = privacy
        self._classifier = classifier

    async def analyze(
        self,
        context: RequestContext,
        request: InferenceRequest,
        policy: EffectivePolicy,
    ) -> AnalysisResult:
        # Both adapters are local. Nothing is forwarded while either task is running.
        text = "\n".join(message.content for message in request.messages)
        privacy_task = asyncio.create_task(
            self._privacy.sanitize(context, request, policy)
        )
        classifier_task = asyncio.create_task(self._classifier.classify(text))
        privacy_result, classifier_result = await asyncio.gather(
            privacy_task, classifier_task, return_exceptions=True
        )
        if isinstance(privacy_result, BaseException):
            raise privacy_result
        score = (
            None if isinstance(classifier_result, BaseException) else classifier_result
        )
        return AnalysisResult(privacy_result, score)
