"""Privacy-filtered, deterministic model selection and guarded fallback."""

import asyncio
import random
import time
from collections.abc import AsyncGenerator, AsyncIterator, Callable
from contextlib import aclosing, asynccontextmanager
from dataclasses import dataclass, replace
from decimal import Decimal
from typing import Literal, Protocol

from aegis.application.guarded_execution import GuardedExecutor
from aegis.application.parallel_analysis import AnalysisResult, ParallelAnalysis
from aegis.application.ports import AnalysisOverloaded, Provider
from aegis.application.privacy import EffectivePolicy, PrivacyError
from aegis.application.telemetry import Telemetry
from aegis.application.threshold_router import ThresholdRouter
from aegis.application.timing import measure
from aegis.application.token_estimation import (
    OutputTokenEstimator,
    TokenEstimate,
    TokenEstimator,
)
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
    protocol: str = "openai_compatible"
    tokenizer: str | None = None
    cached_input_cost_per_million: Decimal | None = None
    cache_creation_cost_per_million: Decimal | None = None
    reasoning_cost_per_million: Decimal | None = None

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
        for cost in (
            self.input_cost_per_million,
            self.output_cost_per_million,
            self.cached_input_cost_per_million,
            self.cache_creation_cost_per_million,
            self.reasoning_cost_per_million,
        ):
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
        token_estimator: TokenEstimator | None = None,
        skip_single_tier: bool = False,
        long_context_threshold: int | None = None,
        long_context_policy: Literal[
            "capable", "context_aware", "conditional"
        ] = "capable",
    ) -> None:
        if (
            concurrency < 1
            or timeout <= 0
            or retries < 0
            or circuit_failures < 0
            or circuit_reset_seconds <= 0
            or pending_requests < 0
            or cost_mode not in ("price_weight", "token_estimate", "provider_aware")
            or (cost_mode == "provider_aware" and token_estimator is None)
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
        self._token_estimator = token_estimator
        self._output_estimator = OutputTokenEstimator()
        self._skip_single_tier = skip_single_tier
        self._long_context_threshold = long_context_threshold
        self._long_context_policy = long_context_policy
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
    async def _admit(
        self, on_admission: Callable[[], None] | None = None
    ) -> AsyncIterator[None]:
        # No await between checking and incrementing: admission is atomic on
        # the event loop. The permit includes requests waiting for execution.
        if self._admitted >= self._admission_limit:
            raise AnalysisOverloaded("Request capacity exhausted")
        self._admitted += 1
        try:
            if on_admission is not None:
                on_admission()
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
            cached = usage.cached_input_tokens or 0
            created = usage.cache_creation_input_tokens or 0
            if cached + created > usage.input_tokens:
                return  # Inconsistent usage: not suitable for a cost record.
            if (cached and model.cached_input_cost_per_million is None) or (
                created and model.cache_creation_cost_per_million is None
            ):
                return  # A standard input price is not a verified cache rate.
            reasoning = usage.reasoning_tokens
            reasoning_price = model.reasoning_cost_per_million
            if reasoning_price is not None and (
                reasoning is None or reasoning > usage.output_tokens
            ):
                return  # The separately priced usage split was not reported reliably.
            # Existing adapters report reasoning as an output subset (not additive).
            output_cost = usage.output_tokens * model.output_cost_per_million
            if reasoning_price is not None and reasoning is not None:
                output_cost += reasoning * (
                    reasoning_price - model.output_cost_per_million
                )
            self._telemetry.estimated_cost += (
                (usage.input_tokens - cached - created) * model.input_cost_per_million
                + cached * (model.cached_input_cost_per_million or Decimal(0))
                + created * (model.cache_creation_cost_per_million or Decimal(0))
                + output_cost
            ) / Decimal(1_000_000)
            self._telemetry.costed_requests += 1

    def _provider_aware_rank(
        self, models: tuple[RegisteredModel, ...], request: InferenceRequest, limit: int
    ) -> tuple[RegisteredModel, ...]:
        assert self._token_estimator is not None
        counts: dict[tuple[str, str | None, str], TokenEstimate] = {}
        scored: list[tuple[RegisteredModel, Decimal | None, int, int]] = []
        for model in models:
            key = model.protocol, model.tokenizer, model.provider_model
            estimate = counts.get(key)
            if estimate is None:
                estimate = self._token_estimator.estimate_input(
                    replace(request, model=model.provider_model),
                    model.protocol,
                    model.tokenizer,
                )
                counts[key] = estimate
            thinking = max(0, request.extensions.gemini_thinking_budget or 0)
            if model.context_window is not None and (
                estimate.context_tokens + limit + thinking > model.context_window
            ):
                continue
            output = self._output_estimator.estimate(
                request, estimate.cost_tokens, limit, self._estimated_output_tokens
            )
            price_in, price_out = (
                model.input_cost_per_million,
                model.output_cost_per_million,
            )
            cost = (
                (estimate.cost_tokens * price_in + output * price_out)
                / Decimal(1_000_000)
                if price_in is not None and price_out is not None
                else None
            )
            scored.append((model, cost, estimate.cost_tokens, output))

        def ranking(
            item: tuple[RegisteredModel, Decimal | None, int, int],
        ) -> tuple[bool, Decimal, str, str]:
            model, cost, _, _ = item
            return (
                cost is None,
                cost if cost is not None else Decimal("Infinity"),
                model.destination,
                model.provider_model,
            )

        scored.sort(key=ranking)
        if scored and self._telemetry is not None:
            _, _, input_tokens, output = scored[0]
            self._telemetry.count("ranking_estimated_input_tokens_total", input_tokens)
            self._telemetry.count("ranking_expected_output_tokens_total", output)
        return tuple(model for model, _, _, _ in scored)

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
            if self._cost_mode == "provider_aware":
                eligible = self._provider_aware_rank(allowed, request, output_limit)
            elif self._cost_mode == "token_estimate":
                eligible = rank_for_workload(allowed, request, output_limit)
            else:
                eligible = filter_context_window(allowed, request, output_limit)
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
            ordered, prepared = await self._select_candidates(
                context, request, policy, candidates
            )
            if self._telemetry is not None:
                self._telemetry.count(f"{ordered[0].tier}_model_selections_total")
            return ordered, prepared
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
            self._record_skip("single_candidate" if self._analysis else "lowest_cost")
            await self._executor.record_routing(context, "routing_lowest_cost")
            prepared = await self._executor.prepare(context, request, policy)
            return self._eligible_after_preparation(candidates, prepared), prepared
        if self._skip_single_tier or self._long_context_threshold is not None:
            prepared = await self._executor.prepare(context, request, policy)
            candidates = self._eligible_after_preparation(candidates, prepared)
            skip = self._skip_reason(request, candidates)
            if skip is not None:
                self._record_skip(skip)
                await self._executor.record_routing(context, "routing_lowest_cost")
                if (
                    skip == "long_context"
                    and self._long_context_policy != "context_aware"
                ):
                    candidates = tuple(
                        sorted(candidates, key=lambda m: m.tier != "capable")
                    )
                return candidates, prepared
            score, distribution = await self._analysis.classify(
                request, context.application_id
            )
            analyzed = AnalysisResult(prepared, score, distribution)
        else:
            analyzed = await self._analysis.analyze(context, request, policy)
            candidates = self._eligible_after_preparation(candidates, analyzed.prepared)
        ids = {str(index): model for index, model in enumerate(candidates)}
        efficient = tuple(
            key for key, model in ids.items() if model.tier == "efficient"
        )
        capable = tuple(key for key, model in ids.items() if model.tier == "capable")
        try:
            with measure("tier_policy_ms"):
                if isinstance(self._tier_router, ThresholdRouter):
                    selected = await self._tier_router.order_distribution(
                        analyzed.prepared.request,
                        analyzed.distribution,
                        analyzed.strong_probability,
                        efficient,
                        capable,
                    )
                    predicted = analyzed.distribution is not None
                else:
                    with measure("switchyard_ms"):
                        selected = await self._tier_router.order(
                            analyzed.prepared.request,
                            analyzed.strong_probability,
                            efficient,
                            capable,
                        )
                    predicted = analyzed.strong_probability is not None
            reason = "routing_classifier" if predicted else "routing_fallback"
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

    def _record_skip(self, reason: str) -> None:
        if self._telemetry is not None:
            self._telemetry.count("classifier_skipped_total")
            self._telemetry.count(f"classifier_skip_{reason}_total")

    def _skip_reason(
        self, request: InferenceRequest, candidates: tuple[RegisteredModel, ...]
    ) -> str | None:
        if len(candidates) == 1:
            return "single_candidate"
        if self._skip_single_tier and len({model.tier for model in candidates}) == 1:
            return "single_tier"
        if (
            self._long_context_threshold is not None
            and (estimate_input_tokens(request) + 3) // 4
            >= self._long_context_threshold
        ):
            assert self._analysis is not None
            selector = self._analysis.selector
            if (
                self._long_context_policy != "conditional"
                or (
                    len(selector.select(request).text.encode("utf-8")) // 4
                    if selector is not None
                    else estimate_input_tokens(request) // 4
                )
                >= self._analysis.budget.tokens
            ):
                return "long_context"
        return None

    async def infer(
        self,
        context: RequestContext,
        request: InferenceRequest,
        policy: EffectivePolicy,
        *,
        on_admission: Callable[[], None] | None = None,
    ) -> InferenceResponse:
        if request.stream:
            raise RoutingError("Streaming is not supported")
        candidates = self._registry.for_request(request, policy)
        failure_code = "provider_unavailable"
        try:
            async with asyncio.timeout(self._timeout):
                async with self._admit(on_admission):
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
        *,
        on_admission: Callable[[], None] | None = None,
    ) -> AsyncGenerator[StreamEvent]:
        if not request.stream:
            raise RoutingError("Streaming request required")
        candidates = self._registry.for_request(request, policy)
        failure_code = "provider_unavailable"
        try:
            async with asyncio.timeout(self._timeout):
                async with self._admit(on_admission):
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
