"""Join local classification with mandatory privacy processing before routing."""

import asyncio
import math
from dataclasses import dataclass
from typing import Protocol

from aegis.application.privacy import EffectivePolicy, PrivacyProcessor
from aegis.application.timing import measure
from aegis.domain.contracts import (
    InferenceRequest,
    PreparedInferenceRequest,
    RequestContext,
)


class ComplexityClassifier(Protocol):
    async def classify(self, text: str) -> float: ...


@dataclass(frozen=True, slots=True)
class ComplexityDistribution:
    strong: float
    moderate: float
    weak: float

    def __post_init__(self) -> None:
        values = (self.strong, self.moderate, self.weak)
        if any(
            not math.isfinite(value) or not 0 <= value <= 1 for value in values
        ) or not math.isclose(sum(values), 1.0, abs_tol=1e-5):
            raise ValueError("Invalid classifier distribution")

    @property
    def confidence(self) -> float:
        return max(self.strong, self.moderate, self.weak)


@dataclass(frozen=True, slots=True)
class AnalysisResult:
    prepared: PreparedInferenceRequest
    strong_probability: float | None
    distribution: ComplexityDistribution | None = None

    @property
    def sanitized(self) -> InferenceRequest:
        """Compatibility view for existing internal integrations."""
        return self.prepared.request


class ParallelAnalysis:
    def __init__(
        self,
        privacy: PrivacyProcessor,
        classifier: ComplexityClassifier,
        min_classifier_confidence: float = 0.5,
    ) -> None:
        self._privacy = privacy
        self._classifier = classifier
        if not 0 <= min_classifier_confidence <= 1:
            raise ValueError("Invalid classifier confidence threshold")
        self._min_classifier_confidence = min_classifier_confidence

    async def analyze(
        self,
        context: RequestContext,
        request: InferenceRequest,
        policy: EffectivePolicy,
    ) -> AnalysisResult:
        # Both adapters are local. Nothing is forwarded while either task is running.
        text = "\n".join(message.content for message in request.messages)
        privacy_task = asyncio.create_task(
            self._privacy.prepare(context, request, policy)
        )

        async def classify() -> tuple[float | None, ComplexityDistribution | None]:
            distribution_fn = getattr(self._classifier, "classify_distribution", None)
            if distribution_fn is None:
                with measure("classification_wall_ms"):
                    score = await self._classifier.classify(text)
                if not math.isfinite(score) or not 0 <= score <= 1:
                    raise ValueError("Invalid classifier score")
                return score, None
            with measure("classification_wall_ms"):
                distribution = await distribution_fn(text)
            distribution_score = (
                distribution.strong
                if distribution.confidence >= self._min_classifier_confidence
                else None
            )
            return distribution_score, distribution

        classifier_task = asyncio.create_task(classify())
        try:
            privacy_result = await privacy_task
            try:
                score, distribution = await classifier_task
            except Exception:  # noqa: BLE001 - classifier failure uses safe fallback
                score, distribution = None, None
            return AnalysisResult(privacy_result, score, distribution)
        finally:
            for task in (privacy_task, classifier_task):
                if not task.done():
                    task.cancel()
            await asyncio.gather(privacy_task, classifier_task, return_exceptions=True)
