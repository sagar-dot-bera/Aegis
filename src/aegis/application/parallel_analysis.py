"""Join local classification with mandatory privacy processing before routing."""

import asyncio
import math
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from time import perf_counter
from typing import Protocol

from aegis.application.analysis_cache import AnalysisCache
from aegis.application.complexity import (
    ClassificationBudget,
    ClassificationInputSelector,
)
from aegis.application.privacy import EffectivePolicy, PrivacyProcessor
from aegis.application.telemetry import Telemetry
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

    @property
    def difficulty_score(self) -> float:
        return min(1.0, self.strong + 0.5 * self.moderate)

    @property
    def margin(self) -> float:
        _, middle, highest = sorted((self.strong, self.moderate, self.weak))
        return highest - middle

    @property
    def entropy(self) -> float:
        return min(
            1.0,
            -sum(p * math.log(p) for p in (self.strong, self.moderate, self.weak) if p)
            / math.log(3),
        )


BoundedClassifier = Callable[
    [str, ClassificationBudget], Awaitable[tuple[ComplexityDistribution | None, bool]]
]
DEFAULT_BUDGET = ClassificationBudget()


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
        *,
        selector: ClassificationInputSelector | None = None,
        budget: ClassificationBudget = DEFAULT_BUDGET,
        timeout: float | None = None,
        telemetry: Telemetry | None = None,
        cache: AnalysisCache[tuple[ComplexityDistribution, bool]] | None = None,
    ) -> None:
        self._privacy = privacy
        self._classifier = classifier
        if not 0 <= min_classifier_confidence <= 1:
            raise ValueError("Invalid classifier confidence threshold")
        self._min_classifier_confidence = min_classifier_confidence
        self.selector = selector
        self.budget = budget
        self._timeout = timeout
        self._telemetry = telemetry
        self._cache = cache
        self._variant = repr((selector, budget))

    def _legacy_score(self, distribution: ComplexityDistribution) -> float | None:
        return (
            distribution.strong
            if distribution.confidence >= self._min_classifier_confidence
            else None
        )

    async def classify(
        self, request: InferenceRequest, namespace: str = ""
    ) -> tuple[float | None, ComplexityDistribution | None]:
        started = perf_counter()
        selection = self.selector.select(request) if self.selector is not None else None
        if selection is not None and selection.omitted and self._telemetry is not None:
            self._telemetry.count("classifier_history_omissions_total")
        text = (
            selection.text
            if selection is not None
            else "\n".join(message.content for message in request.messages)
        )
        bounded: BoundedClassifier | None = getattr(
            self._classifier, "classify_bounded", None
        )
        distribution_fn: Callable[[str], Awaitable[ComplexityDistribution]] | None = (
            getattr(self._classifier, "classify_distribution", None)
        )
        try:
            key = (
                self._cache.key(namespace, self._variant, text) if self._cache else b""
            )
            if self._cache is not None and (cached := self._cache.get(key)) is not None:
                cached_distribution, truncated = cached
                if truncated and self._telemetry is not None:
                    self._telemetry.count("classifier_truncated_total")
                return self._legacy_score(cached_distribution), cached_distribution
            truncated = False
            async with asyncio.timeout(self._timeout):
                with measure("classification_wall_ms"):
                    if self._telemetry is not None:
                        self._telemetry.count("classifier_calls_total")
                    if bounded is not None:
                        distribution, truncated = await bounded(text, self.budget)
                        if truncated and self._telemetry is not None:
                            self._telemetry.count("classifier_truncated_total")
                    elif distribution_fn is not None:
                        distribution = await distribution_fn(text)
                    else:
                        score = await self._classifier.classify(text)
                        if not math.isfinite(score) or not 0 <= score <= 1:
                            raise ValueError("Invalid classifier score")
                        return score, None
            if isinstance(distribution, ComplexityDistribution):
                if self._cache is not None:
                    self._cache.put(key, (distribution, truncated), 256)
                return self._legacy_score(distribution), distribution
        except Exception:  # noqa: BLE001 - do not record exception text or input
            if self._telemetry is not None:
                self._telemetry.count("classifier_failures_total")
        finally:
            if self._telemetry is not None:
                self._telemetry.count(
                    "classifier_wall_microseconds_total",
                    int((perf_counter() - started) * 1_000_000),
                )
        if self._telemetry is not None:
            self._telemetry.count("classifier_abstentions_total")
        return None, None

    async def analyze(
        self,
        context: RequestContext,
        request: InferenceRequest,
        policy: EffectivePolicy,
    ) -> AnalysisResult:
        # Both adapters are local. Nothing is forwarded while either task is running.
        privacy_task = asyncio.create_task(
            self._privacy.prepare(context, request, policy)
        )

        classifier_task = asyncio.create_task(
            self.classify(request, context.application_id)
        )
        try:
            privacy_result = await privacy_task
            score, distribution = await classifier_task
            return AnalysisResult(privacy_result, score, distribution)
        finally:
            for task in (privacy_task, classifier_task):
                if not task.done():
                    task.cancel()
            await asyncio.gather(privacy_task, classifier_task, return_exceptions=True)
