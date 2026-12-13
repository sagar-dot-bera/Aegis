"""Privacy-filtered, deterministic model selection and guarded fallback."""

import asyncio
import random
import time
from collections.abc import AsyncGenerator, AsyncIterator
from contextlib import aclosing, asynccontextmanager
from dataclasses import dataclass, replace
from decimal import Decimal
from typing import Protocol

from aegis.application.guarded_execution import GuardedExecutor
from aegis.application.parallel_analysis import ParallelAnalysis
from aegis.application.ports import AnalysisOverloaded, Provider
from aegis.application.privacy import EffectivePolicy, PrivacyError
from aegis.application.telemetry import Telemetry
from aegis.application.timing import measure
from aegis.domain.contracts import (
    TEXT_CAPABILITIES,
    Capability,
    InferenceRequest,
    InferenceResponse,
    PreparedInferenceRequest,
    ProviderCapabilities,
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

    def __init__(
        self,
        message: str = "Provider unavailable",
        *,
        retryable: bool = True,
        retry_after: float | None = None,
        usage: Usage | None = None,
        code: str = "provider_unavailable",
    ) -> None:
        super().__init__(message)
        self.retryable = retryable
        self.retry_after = retry_after
        self.usage = usage
        self.code = code


class RoutingError(Exception):
    """No suitable provider could complete a request."""

    def __init__(self, message: str, code: str = "routing_unavailable") -> None:
        super().__init__(message)
        self.code = code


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
    context_window: int | None = None
    capabilities: ProviderCapabilities | None = None
    max_output_tokens: int | None = None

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
        if self.context_window is not None and self.context_window < 1:
            raise ValueError("Context window must be positive")


def estimate_input_tokens(request: InferenceRequest) -> int:
    """Approximate text tokens with UTF-8 bytes plus a per-message allowance."""
    return sum(len(message.content.encode("utf-8")) + 8 for message in request.messages)


def rank_for_workload(
    models: tuple[RegisteredModel, ...], request: InferenceRequest, output_tokens: int
) -> tuple[RegisteredModel, ...]:
    input_tokens = estimate_input_tokens(request)
    eligible = tuple(
        m
        for m in models
        if m.context_window is None or input_tokens + output_tokens <= m.context_window
    )

    def cost(model: RegisteredModel) -> tuple[bool, Decimal, str, str]:
        unknown = (
            model.input_cost_per_million is None
            or model.output_cost_per_million is None
        )
        estimate = Decimal(0)
        if (
            model.input_cost_per_million is not None
            and model.output_cost_per_million is not None
        ):
            estimate = (
                input_tokens * model.input_cost_per_million
                + output_tokens * model.output_cost_per_million
            ) / Decimal(1_000_000)
        return unknown, estimate, model.destination, model.provider_model

    return tuple(sorted(eligible, key=cost))


def filter_context_window(
    models: tuple[RegisteredModel, ...], request: InferenceRequest, output_tokens: int
) -> tuple[RegisteredModel, ...]:
    """Enforce configured context limits independently of the pricing mode."""
    required = estimate_input_tokens(request) + output_tokens
    return tuple(
        model
        for model in models
        if model.context_window is None or required <= model.context_window
    )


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
        unrestricted = alias == "auto" and not any(
            model.alias == "auto" for model in self.models
        )
        return tuple(
            sorted(
                (
                    m
                    for m in self.models
                    if (m.alias == alias or unrestricted)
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

    def for_request(
        self, request: InferenceRequest, policy: EffectivePolicy
    ) -> tuple[RegisteredModel, ...]:
        with measure("capability_filter_ms"):
            candidates = self.candidates(request.model, policy)
            if not candidates:
                raise RoutingError(
                    "No authorized model is available", "no_authorized_destination"
                )
            roles = frozenset(message.role for message in request.messages)
            required = request.required_capabilities
            compatible = []
            for model in candidates:
                accepts = getattr(model.provider, "accepts", None)
                capabilities = model.capabilities
                supported = (
                    capabilities.supported
                    if capabilities is not None
                    else TEXT_CAPABILITIES
                    | ({Capability.STREAMING} if model.streaming else set())
                )
                if (
                    roles <= model.supported_roles
                    and required <= supported
                    and (not request.stream or model.streaming)
                    and (
                        model.max_output_tokens is None
                        or (request.max_output_tokens or 0) <= model.max_output_tokens
                    )
                    and (accepts is None or accepts(request))
                ):
                    compatible.append(model)
            if not compatible:
                raise RoutingError(
                    "No model supports the requested features", "no_compatible_model"
                )
            return tuple(compatible)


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
        pending_requests: int = 16,
        cost_mode: str = "price_weight",
        estimated_output_tokens: int = 512,
    ) -> None:
        if (
            concurrency < 1
            or timeout <= 0
            or retries < 0
            or circuit_failures < 0
            or circuit_reset_seconds <= 0
            or pending_requests < 0
            or cost_mode not in ("price_weight", "token_estimate")
            or estimated_output_tokens < 1
        ):
            raise ValueError("Invalid execution limits")
        self._registry = registry
        self._executor = executor
        self._semaphore = asyncio.Semaphore(concurrency)
        self._admission_limit = concurrency + pending_requests
        self._admitted = 0
        self._timeout = timeout
        self._cost_mode = cost_mode
        self._estimated_output_tokens = estimated_output_tokens
        if (analysis is None) != (tier_router is None):
            raise ValueError("Analysis and tier router must be configured together")
        self._analysis = analysis
        self._tier_router = tier_router
        self._telemetry = telemetry
        self._retries = retries
        self._circuit_failures = circuit_failures
        self._circuit_reset_seconds = circuit_reset_seconds
        self._circuits: dict[tuple[str, str, str], tuple[int, float]] = {}
        self._probes: set[tuple[str, str, str]] = set()

    @asynccontextmanager
    async def _admit(self) -> AsyncIterator[None]:
        # No await between checking and incrementing: admission is atomic on
        # the event loop. The permit includes requests waiting for execution.
        if self._admitted >= self._admission_limit:
            raise AnalysisOverloaded("Request capacity exhausted")
        self._admitted += 1
        try:
            with measure("admission_wait_ms"):
                await self._semaphore.acquire()
            try:
                yield
            finally:
                self._semaphore.release()
        finally:
            self._admitted -= 1

    @staticmethod
    def _model_key(model: RegisteredModel) -> tuple[str, str, str]:
        return model.alias, model.destination, model.provider_model

    def _claim(self, model: RegisteredModel) -> tuple[bool, bool]:
        key = self._model_key(model)
        _, opened_until = self._circuits.get(key, (0, 0.0))
        if key in self._probes:
            return False, False
        if not opened_until:
            return True, False
        if time.monotonic() < opened_until:
            return False, False
        self._probes.add(key)
        return True, True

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

    def _release_probe(self, model: RegisteredModel, probe: bool) -> None:
        if probe:
            self._probes.discard(self._model_key(model))

    def _record_usage(self, model: RegisteredModel, usage: Usage | None) -> None:
        if self._telemetry is None:
            return
        self._telemetry.provider_attempts += 1
        if usage is None or not usage.complete:
            self._telemetry.usage_incomplete += 1
        if usage is None:
            return
        self._telemetry.input_tokens += usage.input_tokens or 0
        self._telemetry.output_tokens += usage.output_tokens or 0
        self._telemetry.reasoning_tokens += usage.reasoning_tokens or 0
        self._telemetry.cached_input_tokens += usage.cached_input_tokens or 0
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

    def _eligible_after_preparation(
        self,
        candidates: tuple[RegisteredModel, ...],
        prepared: PreparedInferenceRequest,
    ) -> tuple[RegisteredModel, ...]:
        with measure("model_ranking_ms"):
            allowed = tuple(
                model
                for model in candidates
                if model.destination in prepared.allowed_destinations
            )
            if not allowed:
                raise RoutingError(
                    "No authorized model is available", "no_authorized_destination"
                )
            request = prepared.request
            output_limit = request.max_output_tokens or self._estimated_output_tokens
            eligible = (
                rank_for_workload(allowed, request, output_limit)
                if self._cost_mode == "token_estimate"
                else filter_context_window(allowed, request, output_limit)
            )
            if not eligible:
                raise RoutingError(
                    "Model context limit exceeded", "no_compatible_model"
                )
            return eligible

    async def _order_candidates(
        self,
        context: RequestContext,
        request: InferenceRequest,
        policy: EffectivePolicy,
        candidates: tuple[RegisteredModel, ...],
    ) -> tuple[tuple[RegisteredModel, ...], PreparedInferenceRequest]:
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
    ) -> tuple[tuple[RegisteredModel, ...], PreparedInferenceRequest]:
        if self._analysis is None or self._tier_router is None or len(candidates) == 1:
            await self._executor.record_routing(context, "routing_lowest_cost")
            prepared = await self._executor.prepare(context, request, policy)
            return self._eligible_after_preparation(candidates, prepared), prepared
        analyzed = await self._analysis.analyze(context, request, policy)
        candidates = self._eligible_after_preparation(candidates, analyzed.prepared)
        ids = {str(index): model for index, model in enumerate(candidates)}
        efficient = tuple(
            key for key, model in ids.items() if model.tier == "efficient"
        )
        capable = tuple(key for key, model in ids.items() if model.tier == "capable")
        try:
            with measure("switchyard_ms"):
                selected = await self._tier_router.order(
                    analyzed.prepared.request,
                    analyzed.strong_probability,
                    efficient,
                    capable,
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
        ordered = tuple(ids[key] for key in selected) + tuple(
            model for key, model in ids.items() if key not in selected
        )
        return ordered, analyzed.prepared

    async def infer(
        self,
        context: RequestContext,
        request: InferenceRequest,
        policy: EffectivePolicy,
    ) -> InferenceResponse:
        if request.stream:
            raise RoutingError("Streaming is not supported")
        candidates = self._registry.for_request(request, policy)
        failure_code = "provider_unavailable"
        try:
            async with asyncio.timeout(self._timeout):
                async with self._admit():
                    candidates, prepared = await self._order_candidates(
                        context, request, policy, candidates
                    )
                    for model in candidates:
                        for attempt in range(self._retries + 1):
                            available, probe = self._claim(model)
                            if not available:
                                break
                            try:
                                result = await self._executor.execute(
                                    context,
                                    prepared,
                                    policy,
                                    model.destination,
                                    model.provider,
                                    provider_model=model.provider_model,
                                )
                                self._success(model)
                                self._record_usage(model, result.usage)
                                return replace(result, model=request.model)
                            except ProviderUnavailable as exc:
                                failure_code = exc.code
                                self._record_usage(model, exc.usage)
                                if not exc.retryable:
                                    if probe:
                                        self._success(model)
                                    break
                                self._failure(model)
                                if (
                                    attempt < self._retries
                                    and not self._circuits.get(
                                        self._model_key(model), (0, 0.0)
                                    )[1]
                                ):
                                    await asyncio.sleep(
                                        exc.retry_after
                                        if exc.retry_after is not None
                                        else random.uniform(
                                            0.05, min(2.0, 0.2 * 2**attempt)
                                        )
                                    )
                            finally:
                                self._release_probe(model, probe)
        except TimeoutError:
            raise RoutingError("Inference timed out", "timeout") from None
        except PrivacyError:
            raise
        finally:
            await self._executor.clear_request(context)
        raise RoutingError("No authorized provider was available", failure_code)

    async def stream(
        self,
        context: RequestContext,
        request: InferenceRequest,
        policy: EffectivePolicy,
    ) -> AsyncGenerator[StreamEvent]:
        if not request.stream:
            raise RoutingError("Streaming request required")
        candidates = self._registry.for_request(request, policy)
        failure_code = "provider_unavailable"
        try:
            async with asyncio.timeout(self._timeout):
                async with self._admit():
                    candidates, prepared = await self._order_candidates(
                        context, request, policy, candidates
                    )
                    for model in candidates:
                        for attempt in range(self._retries + 1):
                            available, probe = self._claim(model)
                            if not available:
                                break
                            started = False
                            try:
                                async with aclosing(
                                    self._executor.stream(
                                        context,
                                        prepared,
                                        policy,
                                        model.destination,
                                        model.provider,
                                        provider_model=model.provider_model,
                                    )
                                ) as events:
                                    async for event in events:
                                        if event.kind == "done":
                                            self._record_usage(model, event.usage)
                                            self._success(model)
                                        started = True
                                        yield event
                                self._success(model)
                                return
                            except ProviderUnavailable as exc:
                                failure_code = exc.code
                                self._record_usage(model, exc.usage)
                                if started:
                                    self._failure(model)
                                    raise RoutingError(
                                        "Provider stream interrupted",
                                        "stream_interrupted",
                                    ) from None
                                if not exc.retryable:
                                    if probe:
                                        self._success(model)
                                    break
                                self._failure(model)
                                if (
                                    attempt < self._retries
                                    and not self._circuits.get(
                                        self._model_key(model), (0, 0.0)
                                    )[1]
                                ):
                                    await asyncio.sleep(
                                        exc.retry_after
                                        if exc.retry_after is not None
                                        else random.uniform(
                                            0.05, min(2.0, 0.2 * 2**attempt)
                                        )
                                    )
                            finally:
                                self._release_probe(model, probe)
        except TimeoutError:
            raise RoutingError("Inference timed out", "timeout") from None
        finally:
            await self._executor.clear_request(context)
        raise RoutingError("No authorized provider was available", failure_code)
