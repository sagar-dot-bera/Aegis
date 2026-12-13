"""Direct tier preference; ordinal scores never enter a success field."""

import math
from typing import TYPE_CHECKING

from aegis.application.complexity import ThresholdPolicy
from aegis.application.parallel_analysis import ComplexityDistribution
from aegis.domain.contracts import InferenceRequest

if TYPE_CHECKING:
    from aegis.application.routing import TierRouter


class ThresholdRouter:
    def __init__(self, policy: ThresholdPolicy, legacy: "TierRouter | None" = None):
        self.policy = policy
        self._legacy = legacy

    async def order(
        self,
        request: InferenceRequest,
        score: float | None,
        efficient: tuple[str, ...],
        capable: tuple[str, ...],
    ) -> tuple[str, ...]:
        if score is not None and math.isfinite(score) and 0 <= score <= 1:
            region = self.policy.region(score)
            if (
                region == "easy"
                and self.policy.uncertainty != "guard"
                or region == "moderate"
                and self.policy.moderate == "efficient"
                and score < self.policy.moderate_efficient_ceiling
            ):
                return efficient + capable
        return capable + efficient

    async def order_distribution(
        self,
        request: InferenceRequest,
        distribution: ComplexityDistribution | None,
        legacy_score: float | None,
        efficient: tuple[str, ...],
        capable: tuple[str, ...],
    ) -> tuple[str, ...]:
        if distribution is None:
            return capable + efficient
        score = distribution.difficulty_score
        region = self.policy.region(score)
        reliable = (
            distribution.strong <= self.policy.hard_probability_ceiling
            and distribution.margin >= self.policy.min_margin
            and distribution.entropy <= self.policy.max_entropy
        )
        if region == "easy":
            if self.policy.uncertainty == "guard" and not reliable:
                return capable + efficient
            return efficient + capable
        if region == "moderate":
            if self.policy.moderate == "switchyard" and self._legacy is not None:
                return await self._legacy.order(
                    request, legacy_score, efficient, capable
                )
            if score < self.policy.moderate_efficient_ceiling and (
                self.policy.moderate == "efficient"
                or (self.policy.moderate == "uncertainty" and reliable)
            ):
                return efficient + capable
        return capable + efficient
