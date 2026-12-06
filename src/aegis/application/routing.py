"""Privacy-filtered, deterministic model selection and guarded fallback."""

import asyncio
import time
from collections.abc import AsyncIterator
from contextlib import aclosing
from dataclasses import dataclass, replace
from decimal import Decimal
from typing import Protocol

from aegis.application.guarded_execution import GuardedExecutor
from aegis.application.parallel_analysis import ParallelAnalysis
from aegis.application.ports import Provider
from aegis.application.privacy import EffectivePolicy, PrivacyError
from aegis.application.telemetry import Telemetry
from aegis.domain.contracts import (
    InferenceRequest,
    InferenceResponse,
    RequestContext,
    StreamEvent,
    Usage,
)


class TierRouter(Protocol):
    async def order(
        self,
        request: InferenceRequest,
        score: float | None,
        efficient: tuple[str, ...],
        capable: tuple[str, ...],
    ) -> tuple[str, ...]: ...


class ProviderUnavailable(Exception):
    """A provider attempt failed and may be retried on an authorized model."""


class RoutingError(Exception):
    """No suitable provider could complete a request."""


@dataclass(frozen=True, slots=True)
class RegisteredModel:
    alias: str
    destination: str
    provider_model: str
    input_price: Decimal
    output_price: Decimal
    provider: Provider
    tier: str = "efficient"
    supported_roles: frozenset[str] = frozenset({"system", "user", "assistant"})
    streaming: bool = False
    input_cost_per_million: Decimal | None = None
    output_cost_per_million: Decimal | None = None

    def __post_init__(self) -> None:
        if not self.alias or not self.destination or not self.provider_model:
            raise ValueError("Model identifiers cannot be empty")
        if self.tier not in ("efficient", "capable"):
            raise ValueError("Invalid model tier")
        if not self.supported_roles or not self.supported_roles <= {
            "system",
            "user",
            "assistant",
        }:
            raise ValueError("Invalid supported roles")
        if (
            not self.input_price.is_finite()
            or not self.output_price.is_finite()
            or min(self.input_price, self.output_price) < 0
        ):
            raise ValueError("Prices must be finite and non-negative")
        for cost in (self.input_cost_per_million, self.output_cost_per_million):
            if cost is not None and (not cost.is_finite() or cost < 0):
                raise ValueError("Costs must be finite and non-negative")


class ModelRegistry:
    def __init__(self, models: tuple[RegisteredModel, ...]) -> None:
        if len({(m.alias, m.destination, m.provider_model) for m in models}) != len(
            models
        ):
            raise ValueError("Duplicate model registration")
        self.models = models

    def candidates(
        self,
        alias: str,
        policy: EffectivePolicy,
        roles: frozenset[str] = frozenset(),
        streaming: bool = False,
    ) -> tuple[RegisteredModel, ...]:
        if policy.blocked:
            return ()
        return tuple(
            sorted(
                (
                    m
                    for m in self.models
                    if m.alias == alias
                    and m.destination in policy.destinations.allowed_destinations
                    and roles <= m.supported_roles
                    and (not streaming or m.streaming)
                ),
                key=lambda m: (
                    m.input_price + m.output_price,
                    m.destination,
                    m.provider_model,
                ),
            )
        )


class RoutingService:
    def __init__(
        self,
        registry: ModelRegistry,
        executor: GuardedExecutor,
        concurrency: int = 8,
        timeout: float = 30,
        analysis: ParallelAnalysis | None = None,
        tier_router: TierRouter | None = None,
        telemetry: Telemetry | None = None,
        retries: int = 0,
        circuit_failures: int = 0,
        circuit_reset_seconds: float = 60,
    ) -> None:
        if (
            concurrency < 1
            or timeout <= 0
            or retries < 0
            or circuit_failures < 0
            or circuit_reset_seconds <= 0
        ):
            raise ValueError("Invalid execution limits")
        self._registry = registry
        self._executor = executor
        self._semaphore = asyncio.Semaphore(concurrency)
        self._timeout = timeout
        if (analysis is None) != (tier_router is None):
            raise ValueError("Analysis and tier router must be configured together")
        self._analysis = analysis
        self._tier_router = tier_router
        self._telemetry = telemetry
        self._retries = retries
        self._circuit_failures = circuit_failures
        self._circuit_reset_seconds = circuit_reset_seconds
        self._circuits: dict[tuple[str, str, str], tuple[int, float]] = {}

    @staticmethod
    def _model_key(model: RegisteredModel) -> tuple[str, str, str]:
        return model.alias, model.destination, model.provider_model

    def _available(self, model: RegisteredModel) -> bool:
        _, opened_until = self._circuits.get(self._model_key(model), (0, 0.0))
        if opened_until and time.monotonic() >= opened_until:
            self._circuits.pop(self._model_key(model), None)
            return True
        return not opened_until

    def _failure(self, model: RegisteredModel) -> None:
        if not self._circuit_failures:
            return
        key = self._model_key(model)
        failures, _ = self._circuits.get(key, (0, 0.0))
        failures += 1
        self._circuits[key] = (
            failures,
            time.monotonic() + self._circuit_reset_seconds
            if failures >= self._circuit_failures
            else 0.0,
        )

    def _success(self, model: RegisteredModel) -> None:
        self._circuits.pop(self._model_key(model), None)

    def _record_usage(
        self, model: RegisteredModel, usage: Usage | None, *, streaming: bool
    ) -> None:
        if self._telemetry is None or usage is None:
            return
        if streaming:
            self._telemetry.input_tokens += usage.input_tokens or 0
            self._telemetry.output_tokens += usage.output_tokens or 0
        if (
            usage.input_tokens is not None
            and usage.output_tokens is not None
            and model.input_cost_per_million is not None
            and model.output_cost_per_million is not None
        ):
            self._telemetry.estimated_cost += (
                usage.input_tokens * model.input_cost_per_million
                + usage.output_tokens * model.output_cost_per_million
            ) / Decimal(1_000_000)
            self._telemetry.costed_requests += 1

    async def _order_candidates(
        self,
        context: RequestContext,
        request: InferenceRequest,
        policy: EffectivePolicy,
        candidates: tuple[RegisteredModel, ...],
    ) -> tuple[RegisteredModel, ...]:
        started = time.monotonic()
        try:
            return await self._select_candidates(context, request, policy, candidates)
        finally:
            if self._telemetry is not None:
                self._telemetry.routing_decisions += 1
                self._telemetry.routing_duration_seconds += time.monotonic() - started

    async def _select_candidates(
        self,
        context: RequestContext,
        request: InferenceRequest,
        policy: EffectivePolicy,
        candidates: tuple[RegisteredModel, ...],
    ) -> tuple[RegisteredModel, ...]:
        if self._analysis is None or self._tier_router is None:
            await self._executor.record_routing(context, "routing_lowest_cost")
            return candidates
        analyzed = await self._analysis.analyze(context, request, policy)
        ids = {str(index): model for index, model in enumerate(candidates)}
        efficient = tuple(
            key for key, model in ids.items() if model.tier == "efficient"
        )
        capable = tuple(key for key, model in ids.items() if model.tier == "capable")
        try:
            selected = await self._tier_router.order(
                analyzed.sanitized, analyzed.strong_probability, efficient, capable
            )
            reason = (
                "routing_classifier"
                if analyzed.strong_probability is not None
                else "routing_fallback"
            )
        except Exception:  # noqa: BLE001 - use authorized deterministic fallback
            selected = capable + efficient
            reason = "routing_fallback"
        if (
            not selected
            or len(set(selected)) != len(selected)
            or not set(selected) <= ids.keys()
        ):
            raise RoutingError("Invalid routing decision")
        await self._executor.record_routing(context, reason)
        # The router may return only its preferred model. Preserve the remaining
        # privacy-approved candidates as deterministic fallback choices.
        return tuple(ids[key] for key in selected) + tuple(
            model for key, model in ids.items() if key not in selected
        )

    async def infer(
        self,
        context: RequestContext,
        request: InferenceRequest,
        policy: EffectivePolicy,
    ) -> InferenceResponse:
        if request.stream:
            raise RoutingError("Streaming is not supported")
        candidates = self._registry.candidates(
            request.model,
            policy,
            frozenset(message.role for message in request.messages),
        )
        if not candidates:
            raise RoutingError("No authorized model is available")
        try:
            async with asyncio.timeout(self._timeout):
                async with self._semaphore:
                    candidates = await self._order_candidates(
                        context, request, policy, candidates
                    )
                    for model in candidates:
                        for _ in range(self._retries + 1):
                            if not self._available(model):
                                break
                            try:
                                result = await self._executor.execute(
                                    context,
                                    replace(request, model=model.provider_model),
                                    policy,
                                    model.destination,
                                    model.provider,
                                )
                                self._success(model)
                                self._record_usage(model, result.usage, streaming=False)
                                return replace(result, model=request.model)
                            except ProviderUnavailable:
                                self._failure(model)
        except TimeoutError:
            raise RoutingError("Inference timed out") from None
        except PrivacyError:
            raise
        raise RoutingError("No authorized provider was available")

    async def stream(
        self,
        context: RequestContext,
        request: InferenceRequest,
        policy: EffectivePolicy,
    ) -> AsyncIterator[StreamEvent]:
        if not request.stream:
            raise RoutingError("Streaming request required")
        candidates = self._registry.candidates(
            request.model,
            policy,
            frozenset(message.role for message in request.messages),
            streaming=True,
        )
        if not candidates:
            raise RoutingError("No authorized model is available")
        try:
            async with asyncio.timeout(self._timeout):
                async with self._semaphore:
                    candidates = await self._order_candidates(
                        context, request, policy, candidates
                    )
                    for model in candidates:
                        for _ in range(self._retries + 1):
                            if not self._available(model):
                                break
                            started = False
                            try:
                                async with aclosing(
                                    self._executor.stream(
                                        context,
                                        replace(request, model=model.provider_model),
                                        policy,
                                        model.destination,
                                        model.provider,
                                    )
                                ) as events:
                                    async for event in events:
                                        if event.kind == "done":
                                            self._record_usage(
                                                model, event.usage, streaming=True
                                            )
                                            self._success(model)
                                        started = True
                                        yield event
                                self._success(model)
                                return
                            except ProviderUnavailable:
                                self._failure(model)
                                if started:
                                    raise RoutingError(
                                        "Provider stream interrupted"
                                    ) from None
        except TimeoutError:
            raise RoutingError("Inference timed out") from None
        raise RoutingError("No authorized provider was available")
