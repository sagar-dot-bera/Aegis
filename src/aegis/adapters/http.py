"""HTTP boundary and application composition."""

import asyncio
import contextlib
import json
import os
import re
import secrets
import time
import tomllib
import uuid
from collections import deque
from collections.abc import AsyncGenerator, AsyncIterator, Callable, Coroutine
from contextlib import asynccontextmanager
from dataclasses import replace
from decimal import Decimal
from pathlib import Path
from typing import Any, Literal

import httpx
from dotenv import dotenv_values
from fastapi import Depends, FastAPI, Header, Request
from fastapi.responses import (
    JSONResponse,
    PlainTextResponse,
    Response,
    StreamingResponse,
)
from fastapi.routing import APIRoute
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SecretStr,
    model_validator,
)
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
)
from starlette.types import Receive, Scope, Send
from tokenizers import Tokenizer

from aegis.adapters.bounded_executor import BoundedExecutor
from aegis.adapters.contextual_detection import ContextualDetector
from aegis.adapters.gemini_provider import GeminiProvider
from aegis.adapters.horizon import REVISION as HORIZON_REVISION
from aegis.adapters.horizon import HorizonDetector
from aegis.adapters.hybrid_detection import HybridDetector
from aegis.adapters.inbound import (
    InboundRegistry,
    ProtocolName,
    ResponseWriter,
    UnsupportedFeature,
    error_body,
    sse,
)
from aegis.adapters.local_models import LocalModelOptions, LocalModelRegistry
from aegis.adapters.native_providers import NativeProvider
from aegis.adapters.openai_provider import OpenAICompatibleProvider
from aegis.adapters.response_limits import ResponseLimits
from aegis.adapters.sqlite_audit import SqliteAudit
from aegis.adapters.switchyard_router import SwitchyardRouter
from aegis.adapters.tamarillo import REVISION as TAMARILLO_REVISION
from aegis.adapters.tamarillo import TamarilloClassifier
from aegis.adapters.vault import MemoryVault
from aegis.application.analysis_cache import AnalysisCache
from aegis.application.complexity import (
    ClassificationBudget,
    ClassificationInputSelector,
    InputStrategy,
    ThresholdPolicy,
)
from aegis.application.guarded_execution import GuardedExecutor
from aegis.application.parallel_analysis import ComplexityDistribution, ParallelAnalysis
from aegis.application.ports import AnalysisOverloaded, Provider
from aegis.application.privacy import (
    PrivacyError,
    PrivacyProcessingError,
    PrivacyProcessor,
    Rule,
    combine_rules,
)
from aegis.application.routing import (
    ModelRegistry,
    RegisteredModel,
    RoutingError,
    RoutingService,
)
from aegis.application.telemetry import Telemetry
from aegis.application.threshold_router import ThresholdRouter
from aegis.application.timing import measure, record, request_timings
from aegis.application.token_estimation import LocalTokenEstimator
from aegis.domain.contracts import (
    TEXT_CAPABILITIES,
    Capability,
    EntitySpan,
    InferenceError,
    PrivacyAction,
    ProviderCapabilities,
    RequestContext,
)

_PROTOCOL_EXTENSIONS = {
    "openai_compatible": frozenset({Capability.OPENAI_REASONING}),
    "gemini": frozenset(),
    "anthropic": frozenset({Capability.ANTHROPIC_CACHE}),
    "gemini_native": frozenset({Capability.GEMINI_THINKING}),
}


class ProviderLimitsConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    context_window: int | None = Field(default=None, ge=1)
    max_output_tokens: int | None = Field(default=None, ge=1)


_SENSITIVITY_ACTIONS = {
    "normal": PrivacyAction.ALLOW,
    "confidential": PrivacyAction.LOCAL_ONLY,
    "restricted": PrivacyAction.BLOCK,
}


class ProviderPricingConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    input_cost_per_million: Decimal | None = Field(
        default=None, ge=0, allow_inf_nan=False
    )
    output_cost_per_million: Decimal | None = Field(
        default=None, ge=0, allow_inf_nan=False
    )
    cached_input_cost_per_million: Decimal | None = Field(
        default=None, ge=0, allow_inf_nan=False
    )
    cache_creation_cost_per_million: Decimal | None = Field(
        default=None, ge=0, allow_inf_nan=False
    )
    reasoning_cost_per_million: Decimal | None = Field(
        default=None, ge=0, allow_inf_nan=False
    )


class ProviderConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)
    alias: str = Field(min_length=1)
    destination: str = Field(min_length=1)
    provider_model: str = Field(min_length=1)
    kind: Literal["openai_compatible", "gemini", "anthropic", "gemini_native"] = (
        "openai_compatible"
    )
    base_url: str | None = None
    tokenizer: str | None = None
    api_key: SecretStr
    input_price: Decimal = Decimal(0)
    output_price: Decimal = Decimal(0)
    input_cost_per_million: Decimal | None = Field(
        default=None, ge=0, allow_inf_nan=False
    )
    output_cost_per_million: Decimal | None = Field(
        default=None, ge=0, allow_inf_nan=False
    )
    context_window: int | None = Field(default=None, ge=1)
    tier: Literal["efficient", "capable"] = "efficient"
    supported_roles: frozenset[Literal["system", "user", "assistant"]] = frozenset(
        {"system", "user", "assistant"}
    )
    streaming: bool = False
    stream_usage: bool = False
    capabilities: dict[Capability, bool] = Field(default_factory=dict)
    limits: ProviderLimitsConfig = Field(default_factory=ProviderLimitsConfig)
    pricing: ProviderPricingConfig = Field(default_factory=ProviderPricingConfig)
    output_token_parameter: Literal["max_tokens", "max_completion_tokens"] = (
        "max_tokens"
    )

    @model_validator(mode="after")
    def validate_endpoint(self) -> "ProviderConfig":
        if self.kind == "openai_compatible" and not self.base_url:
            raise ValueError("OpenAI-compatible providers require a base URL")
        if self.kind == "gemini" and self.base_url is not None:
            raise ValueError("Gemini uses its fixed Google endpoint")
        if self.kind == "gemini" and self.output_token_parameter != "max_tokens":
            raise ValueError("Gemini uses max_tokens on the OpenAI-compatible endpoint")
        if self.stream_usage and not (
            self.streaming or self.capabilities.get(Capability.STREAMING)
        ):
            raise ValueError("Stream usage requires streaming support")
        if self.kind in {"anthropic", "gemini_native"} and (
            self.stream_usage or self.output_token_parameter != "max_tokens"
        ):
            raise ValueError(
                "OpenAI compatibility options do not apply to native adapters"
            )
        native = self.kind in {"anthropic", "gemini_native"}
        available = (
            TEXT_CAPABILITIES | _PROTOCOL_EXTENSIONS[self.kind] | {Capability.STREAMING}
        )
        if native or self.stream_usage:
            available |= {Capability.USAGE}
        if any(
            enabled and capability not in available
            for capability, enabled in self.capabilities.items()
        ):
            raise ValueError("Capability is not implemented by this adapter")
        if self.streaming and self.capabilities.get(Capability.STREAMING) is False:
            raise ValueError("Conflicting streaming capabilities")
        if self.stream_usage and self.capabilities.get(Capability.USAGE) is False:
            raise ValueError("Conflicting stream usage capabilities")
        for key, nested in (
            ("context_window", self.limits.context_window),
            ("input_cost_per_million", self.pricing.input_cost_per_million),
            ("output_cost_per_million", self.pricing.output_cost_per_million),
        ):
            flat = getattr(self, key)
            if flat is not None and nested is not None and flat != nested:
                raise ValueError("Conflicting model settings")
        return self

    def provider_capabilities(self) -> ProviderCapabilities:
        supported = set(TEXT_CAPABILITIES)
        if self.streaming:
            supported.add(Capability.STREAMING)
        if self.stream_usage or self.kind in {"anthropic", "gemini_native"}:
            supported.add(Capability.USAGE)
        for feature, enabled in self.capabilities.items():
            if enabled:
                supported.add(feature)
            else:
                supported.discard(feature)
        return ProviderCapabilities(frozenset(supported))


def _openai(
    config: ProviderConfig, client: httpx.AsyncClient, limits: ResponseLimits
) -> Provider:
    return OpenAICompatibleProvider(
        config.base_url or "",
        config.api_key.get_secret_value(),
        client,
        config.stream_usage,
        config.output_token_parameter,
        config.capabilities.get(Capability.OPENAI_REASONING, False),
        limits,
    )


def _gemini_compat(
    config: ProviderConfig, client: httpx.AsyncClient, limits: ResponseLimits
) -> Provider:
    return GeminiProvider(
        config.api_key.get_secret_value(), client, config.stream_usage, limits
    )


_PROVIDER_FACTORIES: dict[
    str, Callable[[ProviderConfig, httpx.AsyncClient, ResponseLimits], Provider]
] = {
    "openai_compatible": _openai,
    "gemini": _gemini_compat,
    "anthropic": lambda config, client, limits: NativeProvider(
        "anthropic", config.api_key.get_secret_value(), client, config.base_url, limits
    ),
    "gemini_native": lambda config, client, limits: NativeProvider(
        "gemini", config.api_key.get_secret_value(), client, config.base_url, limits
    ),
}


def _model(
    config: ProviderConfig, client: httpx.AsyncClient, limits: ResponseLimits
) -> RegisteredModel:
    capabilities = config.provider_capabilities()
    return RegisteredModel(
        config.alias,
        config.destination,
        config.provider_model,
        config.input_price,
        config.output_price,
        _PROVIDER_FACTORIES[config.kind](config, client, limits),
        config.tier,
        frozenset(config.supported_roles),
        Capability.STREAMING in capabilities.supported,
        config.input_cost_per_million
        if config.input_cost_per_million is not None
        else config.pricing.input_cost_per_million,
        config.output_cost_per_million
        if config.output_cost_per_million is not None
        else config.pricing.output_cost_per_million,
        config.context_window or config.limits.context_window,
        capabilities,
        config.limits.max_output_tokens,
        config.kind,
        config.tokenizer,
        config.pricing.cached_input_cost_per_million,
        config.pricing.cache_creation_cost_per_million,
        config.pricing.reasoning_cost_per_million,
    )


class CacheConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    enabled: bool = False
    max_entries: int = Field(default=1024, ge=1, le=100_000)
    max_bytes: int = Field(default=4_194_304, ge=256, le=67_108_864)
    ttl_seconds: float = Field(default=300, gt=0, le=86_400)

    def build[T](
        self, version: str, telemetry: Telemetry, metric: str
    ) -> AnalysisCache[T] | None:
        if not self.enabled:
            return None
        return AnalysisCache(
            version,
            self.max_entries,
            self.max_bytes,
            self.ttl_seconds,
            telemetry=telemetry,
            metric=metric,
        )


class PerformanceConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    max_ingress_requests: int = Field(default=16, ge=1, le=1024)
    max_upstream_response_bytes: int = Field(default=2_000_000, ge=1, le=64_000_000)
    max_upstream_stream_bytes: int = Field(default=8_000_000, ge=1, le=128_000_000)
    detection_cache: CacheConfig = CacheConfig(max_entries=4096, max_bytes=16_777_216)
    complexity_cache: CacheConfig = CacheConfig()
    tokenizers: dict[str, Path] = Field(default_factory=dict)


class ComplexityConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    low_threshold: float = Field(default=0.30, ge=0, le=1)
    high_threshold: float = Field(default=0.65, ge=0, le=1)
    moderate_policy: Literal["capable", "efficient", "uncertainty", "switchyard"] = (
        "capable"
    )
    uncertainty_strategy: Literal["diagnostic", "guard"] = "diagnostic"
    moderate_efficient_ceiling: float = Field(default=0.40, ge=0, le=1)
    hard_probability_ceiling: float = Field(default=0.20, ge=0, le=1)
    min_margin: float = Field(default=0.10, ge=0, le=1)
    max_entropy: float = Field(default=0.85, ge=0, le=1)
    input_strategy: InputStrategy | None = None
    context_messages: int = Field(default=4, ge=1, le=16)
    max_classifier_tokens: int = Field(default=2048, ge=4, le=2048)
    truncation_strategy: Literal["abstain", "head_tail"] = "abstain"
    head_ratio: float = Field(default=0.25, gt=0, lt=1)
    trust_truncated: bool = False
    classifier_timeout_seconds: float | None = Field(
        default=None, gt=0, allow_inf_nan=False
    )
    long_context_bypass: bool = False
    long_context_threshold: int = Field(default=4000, ge=1)
    long_context_policy: Literal["capable", "context_aware", "conditional"] = "capable"
    skip_single_tier: bool = False

    @model_validator(mode="after")
    def validate_thresholds(self) -> "ComplexityConfig":
        self.threshold_policy()
        return self

    def threshold_policy(self) -> ThresholdPolicy:
        return ThresholdPolicy(
            self.low_threshold,
            self.high_threshold,
            self.moderate_policy,
            self.uncertainty_strategy,
            self.moderate_efficient_ceiling,
            self.hard_probability_ceiling,
            self.min_margin,
            self.max_entropy,
        )


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="AEGIS_", extra="ignore")
    api_key: SecretStr | None = None
    request_timeout_seconds: float = Field(default=30, gt=0)
    request_read_timeout_seconds: float = Field(default=10, gt=0)
    max_concurrent_requests: int = Field(default=8, ge=1)
    max_pending_requests: int = Field(default=16, ge=0, le=1024)
    analysis_workers: int = Field(default=2, ge=1, le=32)
    analysis_pending_jobs: int = Field(default=16, ge=0, le=1024)
    classifier_analysis_workers: int = Field(default=0, ge=0, le=31)
    privacy_model_threads: int = Field(default=1, ge=1, le=32)
    classifier_model_threads: int = Field(default=1, ge=1, le=32)
    max_request_body_bytes: int = Field(default=1_000_000, ge=1024)
    audit_db: Path | None = None
    audit_retention_days: int | None = Field(default=None, ge=1)
    routing_strategy: Literal["switchyard", "lowest_cost", "threshold"] = "switchyard"
    complexity: ComplexityConfig = Field(default_factory=ComplexityConfig)
    performance: PerformanceConfig = Field(default_factory=PerformanceConfig)
    routing_strong_threshold: float = Field(default=0.3, gt=0, lt=1)
    classifier_min_confidence: float = Field(default=0.5, ge=0, le=1)
    cost_mode: Literal["price_weight", "token_estimate", "provider_aware"] = (
        "price_weight"
    )
    estimated_output_tokens: int = Field(default=512, ge=1)
    max_output_tokens: int = Field(default=512, ge=1)
    requests_per_minute: int = Field(default=0, ge=0)
    provider_retries: int = Field(default=0, ge=0, le=5)
    circuit_failures: int = Field(default=0, ge=0)
    circuit_reset_seconds: float = Field(default=60, gt=0)
    model_dir: Path = Path("models/horizon")
    classifier_dir: Path = Path("models/tamarillo")
    privacy_model_manifest: Path | None = None
    classifier_model_manifest: Path | None = None
    privacy_model_adapter: str = "horizon"
    classifier_model_adapter: str = "tamarillo"
    ner_threshold: float = Field(default=0.5, ge=0, le=1)
    privacy_action: PrivacyAction = PrivacyAction.BLOCK
    # Keys are normalized to stable upper-snake-case detector categories.
    # Unlisted categories follow privacy_action for backwards compatibility.
    privacy_rules: dict[str, PrivacyAction] = Field(default_factory=dict)
    privacy_default_entity_action: PrivacyAction = PrivacyAction.ALLOW
    allowed_destinations: frozenset[str] = frozenset()
    private_destinations: frozenset[str] = frozenset()
    confidential_terms: tuple[str, ...] = ()
    contextual_privacy: bool = False
    providers: tuple[ProviderConfig, ...] = ()

    @model_validator(mode="after")
    def validate_privacy_rules(self) -> "Settings":
        if self.classifier_analysis_workers >= self.analysis_workers:
            raise ValueError("The analysis pool must retain a privacy worker")
        normalized: dict[str, PrivacyAction] = {}
        for category, action in self.privacy_rules.items():
            key = category.upper().replace("-", "_").replace(" ", "_")
            if not re.fullmatch(r"[A-Z][A-Z0-9_]*", key):
                raise ValueError("Invalid privacy rule category")
            if key in normalized and normalized[key] != action:
                raise ValueError("Conflicting rules for one privacy category")
            normalized[key] = action
        self.privacy_rules = normalized
        return self


def _file_settings() -> dict[str, Any]:
    """Load optional TOML defaults, resolving explicit secret references."""
    dotenv = dotenv_values(".env")
    environment = {key: value for key, value in dotenv.items() if value is not None}
    environment.update(os.environ)
    configured_path = environment.get("AEGIS_CONFIG_FILE")
    path = Path(configured_path) if configured_path else Path("aegis.toml")
    if not configured_path and not path.exists():
        return {}
    try:
        with path.open("rb") as source:
            config = tomllib.load(source)
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise ValueError("Cannot read Aegis configuration file") from exc
    unknown = set(config) - set(Settings.model_fields) - {"api_key_env"}
    if unknown:
        raise ValueError(
            "Unknown Aegis configuration field: " + ", ".join(sorted(unknown))
        )

    def resolve_secret(item: dict[str, Any]) -> None:
        if "api_key_env" not in item:
            return
        if "api_key" in item:
            raise ValueError("Specify only one of api_key and api_key_env")
        name = item.pop("api_key_env")
        if not isinstance(name, str) or not re.fullmatch(
            r"[A-Za-z_][A-Za-z0-9_]*", name
        ):
            raise ValueError("Invalid api_key_env name")
        value = environment.get(name)
        if not value:
            raise ValueError(f"Required secret environment variable {name} is missing")
        item["api_key"] = value

    # A higher-priority environment value replaces the entire corresponding field.
    if "AEGIS_API_KEY" not in environment:
        resolve_secret(config)
    else:
        config.pop("api_key_env", None)
    if "AEGIS_PROVIDERS" not in environment and "providers" in config:
        if not isinstance(config["providers"], list):
            raise ValueError("Providers must be an array of tables")
        for provider in config["providers"]:
            if not isinstance(provider, dict):
                raise TypeError("Each provider must be a table")
            resolve_secret(provider)
    return config


class FileSettings(Settings):
    model_config = SettingsConfigDict(
        env_prefix="AEGIS_", extra="ignore", hide_input_in_errors=True
    )

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[Any, ...]:
        return (
            init_settings,
            env_settings,
            dotenv_settings,
            _file_settings,
            file_secret_settings,
        )


def error(
    status: int, code: str, message: str, protocol: ProtocolName = "canonical"
) -> JSONResponse:
    return JSONResponse(
        status_code=status,
        content=error_body(protocol, InferenceError(code, message, status)),
    )


def _unique_json(fields: list[tuple[str, Any]]) -> dict[str, Any]:
    result = dict(fields)
    if len(result) != len(fields):
        raise ValueError("Duplicate JSON field")
    return result


def _routing_error(exc: RoutingError, protocol: ProtocolName) -> InferenceError:
    descriptions = {
        "no_compatible_model": (
            422,
            "No authorized model supports the requested features or limits.",
        ),
        "no_authorized_destination": (
            503,
            "No destination is available for the requested model.",
        ),
        "timeout": (504, "Inference timed out."),
        "upstream_rate_limited": (429, "Provider rate limit exceeded."),
        "invalid_provider_response": (502, "Provider returned an invalid response."),
        "upstream_response_too_large": (
            502,
            "Provider response exceeds the gateway limit.",
        ),
        "stream_interrupted": (502, "Inference stream was interrupted."),
    }
    if protocol == "canonical" and exc.code not in {
        "no_compatible_model",
        "upstream_response_too_large",
    }:
        return InferenceError(
            "routing_unavailable", "No authorized provider is available.", 503
        )
    status, message = descriptions.get(
        exc.code, (503, "No authorized provider is available.")
    )
    return InferenceError(exc.code, message, status)


class TimedRoute(APIRoute):
    def get_route_handler(self) -> Callable[[Request], Coroutine[Any, Any, Response]]:
        handler = super().get_route_handler()

        async def run(request: Request) -> Response:
            if request_timings.get() is not None:
                request.state.parse_started = time.perf_counter()
            return await handler(request)

        return run


class InferenceStream(StreamingResponse):
    """Emit native JSON errors before commitment; use SSE after commitment."""

    def __init__(
        self,
        frames: AsyncGenerator[str | InferenceError],
        protocol: ProtocolName,
        release_ingress: Callable[[], None],
    ) -> None:
        super().__init__(
            (), media_type="text/event-stream", headers={"Cache-Control": "no-cache"}
        )
        self.frames = frames
        self.protocol = protocol
        self.release_ingress = release_ingress

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            self.release_ingress()

    async def stream_response(self, send: Send) -> None:
        async with contextlib.aclosing(self.frames):
            await self._send_frames(send)

    async def _send_frames(self, send: Send) -> None:
        started = False
        async for frame in self.frames:
            if isinstance(frame, InferenceError):
                if not started and self.protocol in ("anthropic", "gemini"):
                    response = error(
                        frame.status, frame.code, frame.message, self.protocol
                    )
                    headers = [
                        pair
                        for pair in self.raw_headers
                        if pair[0] not in (b"content-type", b"content-length")
                    ]
                    await send(
                        {
                            "type": "http.response.start",
                            "status": frame.status,
                            "headers": [*headers, *response.raw_headers],
                        }
                    )
                    await send({"type": "http.response.body", "body": response.body})
                    return
                frame = sse(
                    error_body(self.protocol, frame),
                    "error" if self.protocol == "anthropic" else None,
                )
            if not started:
                started = True
                await send(
                    {
                        "type": "http.response.start",
                        "status": self.status_code,
                        "headers": self.raw_headers,
                    }
                )
            await send(
                {
                    "type": "http.response.body",
                    "body": frame.encode(),
                    "more_body": True,
                }
            )
        await send({"type": "http.response.body", "body": b""})


def create_app(
    settings: Settings | None = None,
    local_models: LocalModelRegistry | None = None,
    *,
    provider_transport: httpx.AsyncBaseTransport | None = None,
) -> FastAPI:
    config = settings or FileSettings(_env_file=".env")  # type: ignore[call-arg]
    registry = local_models or LocalModelRegistry(
        {
            "horizon": lambda options: HorizonDetector(
                options.path, options.threshold, options.executor, options.threads
            )
        },
        {
            "tamarillo": lambda options: TamarilloClassifier(
                options.path, options.executor, options.threads
            )
        },
    )
    telemetry = Telemetry()
    inbound = InboundRegistry()
    request_times: deque[float] = deque()
    ingress_in_use = 0

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.settings = config
        vault = MemoryVault()
        app.state.processor = None
        app.state.analysis = None
        app.state.routing = None
        app.state.readiness_code = "startup_incomplete"
        client = (
            httpx.AsyncClient(transport=provider_transport)
            if provider_transport is not None
            else httpx.AsyncClient()
        )
        classifier_workers = (
            config.classifier_analysis_workers
            if config.routing_strategy != "lowest_cost"
            else 0
        )
        classifier_pending = (
            config.analysis_pending_jobs * classifier_workers // config.analysis_workers
        )
        executor = BoundedExecutor(
            config.analysis_workers - classifier_workers,
            config.analysis_pending_jobs - classifier_pending,
        )
        classifier_executor = (
            BoundedExecutor(classifier_workers, classifier_pending)
            if classifier_workers
            else executor
        )
        detection_cache: AnalysisCache[tuple[EntitySpan, ...]] | None = None
        complexity_cache: AnalysisCache[tuple[ComplexityDistribution, bool]] | None = (
            None
        )
        try:
            stage = "audit_unavailable"
            audit = (
                SqliteAudit(config.audit_db, config.audit_retention_days)
                if config.audit_db
                else None
            )
            if audit is not None:
                await asyncio.to_thread(audit.initialize)
            stage = "privacy_model_unavailable"
            detector = await asyncio.to_thread(
                registry.detector,
                config.privacy_model_adapter,
                LocalModelOptions(
                    config.model_dir,
                    executor,
                    config.privacy_model_threads,
                    config.ner_threshold,
                    config.privacy_model_manifest,
                ),
            )
            detection_cache = config.performance.detection_cache.build(
                repr(
                    (
                        "hybrid-v1",
                        HORIZON_REVISION,
                        config.privacy_model_adapter,
                        config.model_dir,
                        config.privacy_model_manifest,
                        config.ner_threshold,
                        config.confidential_terms,
                    )
                ),
                telemetry,
                "detection_cache",
            )
            app.state.processor = PrivacyProcessor(
                (HybridDetector(detector, config.confidential_terms, executor),),
                vault,
                contextual=ContextualDetector().detect
                if config.contextual_privacy
                else None,
                detection_cache=detection_cache,
            )
            tier_router: SwitchyardRouter | ThresholdRouter | None = None
            complexity = config.complexity
            if config.routing_strategy != "lowest_cost":
                stage = "classifier_unavailable"
                classifier = await asyncio.to_thread(
                    registry.classifier,
                    config.classifier_model_adapter,
                    LocalModelOptions(
                        config.classifier_dir,
                        classifier_executor,
                        config.classifier_model_threads,
                        manifest_path=config.classifier_model_manifest,
                    ),
                )
                complexity_cache = config.performance.complexity_cache.build(
                    repr(
                        (
                            TAMARILLO_REVISION,
                            config.classifier_model_adapter,
                            config.classifier_dir,
                            config.classifier_model_manifest,
                        )
                    ),
                    telemetry,
                    "complexity_cache",
                )
                app.state.analysis = ParallelAnalysis(
                    app.state.processor,
                    classifier,
                    config.classifier_min_confidence,
                    selector=ClassificationInputSelector(
                        complexity.input_strategy, complexity.context_messages
                    )
                    if complexity.input_strategy is not None
                    else None,
                    budget=ClassificationBudget(
                        complexity.max_classifier_tokens,
                        "head_tail"
                        if complexity.input_strategy == "head_tail"
                        else complexity.truncation_strategy,
                        complexity.head_ratio,
                        complexity.trust_truncated,
                    ),
                    timeout=complexity.classifier_timeout_seconds,
                    telemetry=telemetry,
                    cache=complexity_cache,
                )
                legacy = SwitchyardRouter(config.routing_strong_threshold)
                tier_router = (
                    ThresholdRouter(complexity.threshold_policy(), legacy)
                    if config.routing_strategy == "threshold"
                    else legacy
                )
            stage = "provider_configuration_invalid"
            limits = ResponseLimits(
                config.performance.max_upstream_response_bytes,
                config.performance.max_upstream_stream_bytes,
                telemetry,
            )
            models = tuple(_model(p, client, limits) for p in config.providers)
            tokenizers = {}
            if config.cost_mode == "provider_aware":
                for key, path in config.performance.tokenizers.items():
                    tokenizers[key] = await asyncio.to_thread(
                        Tokenizer.from_file, str(path)
                    )
                    tokenizers[key].no_truncation()
                    tokenizers[key].no_padding()
                if any(
                    model.tokenizer is not None and model.tokenizer not in tokenizers
                    for model in models
                ):
                    raise ValueError("Unregistered provider tokenizer")

            def count_tokens(tokenizer: Tokenizer) -> Callable[[str], int]:
                return lambda text: len(
                    tokenizer.encode(text, add_special_tokens=False).ids
                )

            if models:
                app.state.routing = RoutingService(
                    ModelRegistry(models),
                    GuardedExecutor(app.state.processor, vault, audit),
                    concurrency=config.max_concurrent_requests,
                    pending_requests=config.max_pending_requests,
                    cost_mode=config.cost_mode,
                    estimated_output_tokens=config.estimated_output_tokens,
                    token_estimator=LocalTokenEstimator(
                        {key: count_tokens(value) for key, value in tokenizers.items()}
                    )
                    if config.cost_mode == "provider_aware"
                    else None,
                    timeout=config.request_timeout_seconds,
                    analysis=app.state.analysis,
                    tier_router=tier_router,
                    telemetry=telemetry,
                    retries=config.provider_retries,
                    circuit_failures=config.circuit_failures,
                    circuit_reset_seconds=config.circuit_reset_seconds,
                    skip_single_tier=complexity.skip_single_tier,
                    long_context_threshold=(
                        complexity.long_context_threshold
                        if complexity.long_context_bypass
                        else None
                    ),
                    long_context_policy=complexity.long_context_policy,
                )
                app.state.readiness_code = "ready"
            else:
                app.state.readiness_code = "no_providers"
        except Exception:  # noqa: BLE001 - unavailable model must fail closed
            app.state.processor = None
            app.state.routing = None
            app.state.readiness_code = stage
        caches = tuple(
            cache for cache in (detection_cache, complexity_cache) if cache is not None
        )

        async def expire_cache_entries() -> None:
            while True:
                await asyncio.sleep(5)
                for cache in caches:
                    cache.expire()

        tasks = [asyncio.create_task(vault.run_cleanup())]
        if caches:
            tasks.append(asyncio.create_task(expire_cache_entries()))
        try:
            yield
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            for cache in caches:
                cache.clear()
            await client.aclose()
            if classifier_executor is not executor:
                await asyncio.to_thread(
                    classifier_executor.shutdown, wait=True, cancel_futures=True
                )
            await asyncio.to_thread(executor.shutdown, wait=True, cancel_futures=True)

    application = FastAPI(title="Aegis", lifespan=lifespan)
    application.router.route_class = TimedRoute

    @application.middleware("http")
    async def request_id(request: Request, call_next):  # type: ignore[no-untyped-def]
        request.state.request_id = str(uuid.uuid4())
        response = await call_next(request)
        response.headers["X-Request-ID"] = request.state.request_id
        return response

    async def authenticate(authorization: str | None = Header(default=None)) -> None:
        started = time.perf_counter()
        key = config.api_key.get_secret_value() if config.api_key else ""
        supplied = (
            authorization.removeprefix("Bearer ")
            if authorization and authorization.startswith("Bearer ")
            else ""
        )
        if not key or not supplied or not secrets.compare_digest(key, supplied):
            from fastapi import HTTPException

            raise HTTPException(status_code=401, detail="Invalid credentials")
        record("authentication_ms", started)

    def ingress_error(request: Request, protocol: ProtocolName) -> Response | None:
        header = {"anthropic": "x-api-key", "gemini": "x-goog-api-key"}.get(protocol)
        if header is None:
            supplied = request.headers.get("authorization", "")
            supplied = supplied[7:] if supplied.startswith("Bearer ") else ""
        else:
            supplied = request.headers.get(header, "")
        key = config.api_key.get_secret_value() if config.api_key else ""
        if (
            not key
            or not supplied
            or not secrets.compare_digest(key.encode(), supplied.encode())
        ):
            return error(401, "authentication_failed", "Invalid credentials.", protocol)
        if protocol == "gemini":
            if "key" in request.query_params:
                return error(
                    400,
                    "invalid_request",
                    "Use the x-goog-api-key header, not a query credential.",
                    protocol,
                )
            if "alt" in request.query_params and (
                not request.url.path.endswith(":streamGenerateContent")
                or request.query_params.getlist("alt") != ["sse"]
            ):
                return error(
                    422,
                    "unsupported_feature",
                    "Only SSE streaming is supported.",
                    protocol,
                )
        if protocol == "anthropic" and (
            request.headers.get("anthropic-version", "2023-06-01") != "2023-06-01"
            or request.headers.get("anthropic-beta")
        ):
            return error(
                400,
                "unsupported_feature",
                "Unsupported Anthropic API version or beta header.",
                protocol,
            )
        if not config.requests_per_minute:
            return None
        now = time.monotonic()
        while request_times and request_times[0] <= now - 60:
            request_times.popleft()
        if len(request_times) >= config.requests_per_minute:
            return error(429, "rate_limit_exceeded", "Rate limit exceeded.", protocol)
        request_times.append(now)
        return None

    @application.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @application.get("/metrics", dependencies=[Depends(authenticate)])
    async def metrics() -> PlainTextResponse:
        return PlainTextResponse(
            telemetry.render(), media_type="text/plain; version=0.0.4"
        )

    @application.get("/ready")
    async def ready() -> JSONResponse:
        if application.state.routing is None:
            return error(
                503,
                application.state.readiness_code,
                "Inference dependencies are not ready.",
            )
        return JSONResponse({"status": "ready"})

    @application.get("/v1/models", dependencies=[Depends(authenticate)])
    async def list_models() -> dict[str, object]:
        policy = combine_rules(
            (Rule(config.privacy_action, config.allowed_destinations),),
            config.private_destinations,
            tuple(config.privacy_rules.items()),
            config.privacy_default_entity_action,
        )
        aliases = sorted(
            {
                p.alias
                for p in config.providers
                if not policy.blocked
                and p.destination in policy.destinations.allowed_destinations
            }
        )
        return {
            "object": "list",
            "data": [
                {"id": alias, "object": "model", "owned_by": "aegis"}
                for alias in aliases
            ],
        }

    async def inference(
        request: Request,
        protocol: ProtocolName,
        model: str = "",
        stream: bool = False,
    ) -> Response:
        nonlocal ingress_in_use
        with measure("authentication_and_rate_limit_ms"):
            rejected = ingress_error(request, protocol)
        if rejected:
            return rejected
        sensitivity = request.headers.getlist("x-aegis-sensitivity")
        if sensitivity and (
            len(sensitivity) != 1 or sensitivity[0] not in _SENSITIVITY_ACTIONS
        ):
            return error(
                422, "invalid_request", "Invalid sensitivity header.", protocol
            )
        if ingress_in_use >= config.performance.max_ingress_requests:
            telemetry.count("ingress_rejections_total")
            return error(
                503, "ingress_overloaded", "Ingress capacity is full.", protocol
            )
        ingress_in_use += 1
        telemetry.count("ingress_admissions_total")
        held = True

        def release_ingress() -> None:
            nonlocal held, ingress_in_use
            if held:
                ingress_in_use -= 1
                held = False

        result = None
        try:
            result = await inference_admitted(
                request,
                protocol,
                model,
                stream,
                _SENSITIVITY_ACTIONS[sensitivity[0]]
                if sensitivity
                else PrivacyAction.ALLOW,
                release_ingress,
            )
            return result
        finally:
            if not isinstance(result, InferenceStream):
                release_ingress()

    async def inference_admitted(
        request: Request,
        protocol: ProtocolName,
        model: str,
        stream: bool,
        header_action: PrivacyAction,
        release_ingress: Callable[[], None],
    ) -> Response:
        length = request.headers.get("content-length")
        if length and (
            not length.isascii()
            or not length.isdigit()
            or len(length) > 12
            or int(length) > config.max_request_body_bytes
        ):
            return error(
                413, "request_too_large", "Request body exceeds the limit.", protocol
            )
        try:
            with measure("http_body_read_ms"):
                body = bytearray()
                async with asyncio.timeout(config.request_read_timeout_seconds):
                    async for chunk in request.stream():
                        if len(body) + len(chunk) > config.max_request_body_bytes:
                            return error(
                                413,
                                "request_too_large",
                                "Request body exceeds the limit.",
                                protocol,
                            )
                        body.extend(chunk)
            with measure("request_parsing_ms"):
                payload = json.loads(body, object_pairs_hook=_unique_json)
            normalized = inbound.normalize(protocol, payload, model, stream)
        except TimeoutError:
            return error(
                408, "request_timeout", "Request body read timed out.", protocol
            )
        except UnsupportedFeature:
            return error(
                422,
                "unsupported_feature",
                "This request uses an unsupported feature.",
                protocol,
            )
        except (ValueError, TypeError, KeyError, RecursionError):
            return error(422, "invalid_request", "Request validation failed.", protocol)
        if hasattr(request.state, "parse_started"):
            record("http_parse_auth_validation_ms", request.state.parse_started)

        inference_request = normalized.request
        output_limit = inference_request.max_output_tokens
        if output_limit is not None and output_limit > config.max_output_tokens:
            return error(
                422,
                "output_limit_exceeded",
                "Requested output limit exceeds the gateway limit.",
                protocol,
            )
        if output_limit is None:
            inference_request = replace(
                inference_request,
                max_output_tokens=config.max_output_tokens,
                defaulted=frozenset({"max_output_tokens"}),
            )
        routing: RoutingService | None = request.app.state.routing
        if routing is None:
            return error(
                503, "not_ready", "Inference dependencies are not ready.", protocol
            )
        sensitivity_action = _SENSITIVITY_ACTIONS[normalized.sensitivity]
        policy = combine_rules(
            (
                Rule(config.privacy_action, config.allowed_destinations),
                Rule(sensitivity_action, config.allowed_destinations),
                Rule(header_action, config.allowed_destinations),
            ),
            config.private_destinations,
            tuple(config.privacy_rules.items()),
            config.privacy_default_entity_action,
        )
        context = RequestContext(request.state.request_id, "default")
        if policy.blocked:
            return error(
                403,
                "privacy_rejected",
                "Request could not be processed under the privacy policy.",
                protocol,
            )

        writer = ResponseWriter(protocol, context.request_id, inference_request)
        if inference_request.stream:

            async def response_events(
                service: RoutingService,
            ) -> AsyncGenerator[str | InferenceError]:
                started = time.monotonic()
                completed = False
                failure = None
                try:
                    async with contextlib.aclosing(
                        service.stream(
                            context,
                            inference_request,
                            policy,
                            on_admission=release_ingress,
                        )
                    ) as events:
                        async for event in events:
                            frames = writer.event(event)
                            if event.kind == "done":
                                completed = True
                            for frame in frames:
                                yield frame
                except AnalysisOverloaded:
                    failure = InferenceError(
                        "analysis_overloaded", "Local analysis capacity is full.", 503
                    )
                except PrivacyProcessingError:
                    failure = InferenceError(
                        "privacy_processing_failed", "Privacy processing failed.", 503
                    )
                except PrivacyError:
                    failure = InferenceError(
                        "privacy_rejected",
                        "Request could not be processed under the privacy policy.",
                        403,
                    )
                except RoutingError as exc:
                    failure = _routing_error(exc, protocol)
                except Exception:  # noqa: BLE001 - never expose provider errors
                    failure = InferenceError(
                        "stream_failed", "Inference stream failed.", 502
                    )
                finally:
                    telemetry.duration_seconds += time.monotonic() - started
                    if completed:
                        telemetry.succeeded += 1
                    elif failure:
                        telemetry.failed += 1
                    else:
                        telemetry.cancelled += 1
                if failure:
                    yield failure

            return InferenceStream(response_events(routing), protocol, release_ingress)
        started = time.monotonic()
        failure = None
        try:
            result = await routing.infer(
                context, inference_request, policy, on_admission=release_ingress
            )
        except AnalysisOverloaded:
            failure = InferenceError(
                "analysis_overloaded", "Local analysis capacity is full.", 503
            )
        except PrivacyProcessingError:
            failure = InferenceError(
                "privacy_processing_failed", "Privacy processing failed.", 503
            )
        except PrivacyError:
            failure = InferenceError(
                "privacy_rejected",
                "Request could not be processed under the privacy policy.",
                403,
            )
        except RoutingError as exc:
            failure = _routing_error(exc, protocol)
        except asyncio.CancelledError:
            telemetry.cancelled += 1
            raise
        finally:
            telemetry.duration_seconds += time.monotonic() - started
        if failure:
            telemetry.failed += 1
            return error(failure.status, failure.code, failure.message, protocol)
        telemetry.succeeded += 1
        with measure("inbound_response_serialization_ms"):
            return JSONResponse(writer.buffered(result))

    @application.post("/v1/chat/completions")
    async def chat(request: Request) -> Response:
        return await inference(request, "openai")

    @application.post("/v1/inference")
    async def canonical(request: Request) -> Response:
        return await inference(request, "canonical")

    @application.post("/v1/messages")
    async def messages(request: Request) -> Response:
        return await inference(request, "anthropic")

    @application.post("/v1beta/models/{model}:generateContent")
    async def generate_content(model: str, request: Request) -> Response:
        return await inference(request, "gemini", model)

    @application.post("/v1beta/models/{model}:streamGenerateContent")
    async def stream_generate_content(model: str, request: Request) -> Response:
        return await inference(request, "gemini", model, stream=True)

    return application


app = create_app()
