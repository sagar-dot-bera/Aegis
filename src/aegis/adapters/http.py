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
from collections.abc import AsyncIterator, Callable, Coroutine
from contextlib import asynccontextmanager
from decimal import Decimal
from pathlib import Path
from typing import Any, Literal

import httpx
from dotenv import dotenv_values
from fastapi import Depends, FastAPI, Header, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import (
    JSONResponse,
    PlainTextResponse,
    Response,
    StreamingResponse,
)
from fastapi.routing import APIRoute
from pydantic import (
    AliasChoices,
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

from aegis.adapters.bounded_executor import BoundedExecutor
from aegis.adapters.gemini_provider import GeminiProvider
from aegis.adapters.horizon import HorizonDetector
from aegis.adapters.hybrid_detection import HybridDetector
from aegis.adapters.local_models import LocalModelOptions, LocalModelRegistry
from aegis.adapters.openai_provider import OpenAICompatibleProvider
from aegis.adapters.sqlite_audit import SqliteAudit
from aegis.adapters.switchyard_router import SwitchyardRouter
from aegis.adapters.tamarillo import TamarilloClassifier
from aegis.adapters.vault import MemoryVault
from aegis.application.guarded_execution import GuardedExecutor
from aegis.application.parallel_analysis import ParallelAnalysis
from aegis.application.ports import AnalysisOverloaded
from aegis.application.privacy import (
    PrivacyError,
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
from aegis.application.timing import record, request_timings
from aegis.domain.contracts import (
    InferenceRequest,
    Message,
    PrivacyAction,
    RequestContext,
    Usage,
)


class ProviderConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)
    alias: str = Field(min_length=1)
    destination: str = Field(min_length=1)
    provider_model: str = Field(min_length=1)
    kind: Literal["openai_compatible", "gemini"] = "openai_compatible"
    base_url: str | None = None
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
        if self.stream_usage and not self.streaming:
            raise ValueError("Stream usage requires streaming support")
        return self


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="AEGIS_", extra="ignore")
    api_key: SecretStr | None = None
    request_timeout_seconds: float = Field(default=30, gt=0)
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
    routing_strategy: Literal["switchyard", "lowest_cost"] = "switchyard"
    routing_strong_threshold: float = Field(default=0.3, gt=0, lt=1)
    classifier_min_confidence: float = Field(default=0.5, ge=0, le=1)
    cost_mode: Literal["price_weight", "token_estimate"] = "price_weight"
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


class MessageInput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    role: Literal["system", "user", "assistant"]
    content: str = Field(min_length=1, max_length=100_000)


class InferenceInput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    model: str = Field(min_length=1, max_length=256)
    messages: list[MessageInput] = Field(min_length=1, max_length=128)
    stream: bool = False
    sensitivity: Literal["normal", "confidential", "restricted"] = "normal"
    max_output_tokens: int | None = Field(
        default=None,
        ge=1,
        validation_alias=AliasChoices(
            "max_output_tokens", "max_tokens", "max_completion_tokens"
        ),
    )
    temperature: float | None = Field(default=None, ge=0, le=2)

    @model_validator(mode="after")
    def limit_total_content(self) -> "InferenceInput":
        started = time.perf_counter()
        if sum(len(message.content) for message in self.messages) > 100_000:
            raise ValueError("Total message content exceeds the limit")
        record("payload_validation_check_ms", started)
        return self


def error(status: int, code: str, message: str) -> JSONResponse:
    return JSONResponse(
        status_code=status, content={"error": {"code": code, "message": message}}
    )


def _response_usage(usage: Usage | None) -> dict[str, Any] | None:
    if usage is None:
        return None
    result: dict[str, Any] = {
        "prompt_tokens": usage.input_tokens,
        "completion_tokens": usage.output_tokens,
    }
    if usage.total_tokens is not None:
        result["total_tokens"] = usage.total_tokens
    if usage.reasoning_tokens is not None:
        result["completion_tokens_details"] = {
            "reasoning_tokens": usage.reasoning_tokens
        }
    if usage.cached_input_tokens is not None:
        result["prompt_tokens_details"] = {"cached_tokens": usage.cached_input_tokens}
    return result


class TimedRoute(APIRoute):
    def get_route_handler(self) -> Callable[[Request], Coroutine[Any, Any, Response]]:
        handler = super().get_route_handler()

        async def run(request: Request) -> Response:
            if request_timings.get() is not None:
                request.state.parse_started = time.perf_counter()
            return await handler(request)

        return run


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
    request_times: deque[float] = deque()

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
            if config.routing_strategy == "switchyard"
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
            app.state.processor = PrivacyProcessor(
                (HybridDetector(detector, config.confidential_terms, executor),),
                vault,
            )
            tier_router = None
            if config.routing_strategy == "switchyard":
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
                app.state.analysis = ParallelAnalysis(
                    app.state.processor, classifier, config.classifier_min_confidence
                )
                tier_router = SwitchyardRouter(config.routing_strong_threshold)
            stage = "provider_configuration_invalid"
            models = tuple(
                RegisteredModel(
                    p.alias,
                    p.destination,
                    p.provider_model,
                    p.input_price,
                    p.output_price,
                    GeminiProvider(p.api_key.get_secret_value(), client, p.stream_usage)
                    if p.kind == "gemini"
                    else OpenAICompatibleProvider(
                        p.base_url or "",
                        p.api_key.get_secret_value(),
                        client,
                        p.stream_usage,
                        p.output_token_parameter,
                    ),
                    p.tier,
                    frozenset(p.supported_roles),
                    p.streaming,
                    p.input_cost_per_million,
                    p.output_cost_per_million,
                    p.context_window,
                )
                for p in config.providers
            )
            if models:
                app.state.routing = RoutingService(
                    ModelRegistry(models),
                    GuardedExecutor(app.state.processor, vault, audit),
                    concurrency=config.max_concurrent_requests,
                    pending_requests=config.max_pending_requests,
                    cost_mode=config.cost_mode,
                    estimated_output_tokens=config.estimated_output_tokens,
                    timeout=config.request_timeout_seconds,
                    analysis=app.state.analysis,
                    tier_router=tier_router,
                    telemetry=telemetry,
                    retries=config.provider_retries,
                    circuit_failures=config.circuit_failures,
                    circuit_reset_seconds=config.circuit_reset_seconds,
                )
                app.state.readiness_code = "ready"
            else:
                app.state.readiness_code = "no_providers"
        except Exception:  # noqa: BLE001 - unavailable model must fail closed
            app.state.processor = None
            app.state.routing = None
            app.state.readiness_code = stage
        task = asyncio.create_task(vault.run_cleanup())
        try:
            yield
        finally:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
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
        # Reject known oversized bodies before parsing or privacy inspection.
        length = request.headers.get("content-length")
        if length and (
            not length.isdigit() or int(length) > config.max_request_body_bytes
        ):
            return error(413, "request_too_large", "Request body exceeds the limit.")
        if request.method == "POST" and request.url.path in (
            "/v1/inference",
            "/v1/chat/completions",
        ):
            started = time.perf_counter()
            chunks = []
            size = 0
            async for chunk in request.stream():
                size += len(chunk)
                if size > config.max_request_body_bytes:
                    return error(
                        413, "request_too_large", "Request body exceeds the limit."
                    )
                chunks.append(chunk)
            request._body = b"".join(chunks)
            record("http_body_read_ms", started)
        response = await call_next(request)
        response.headers["X-Request-ID"] = request.state.request_id
        return response

    @application.exception_handler(RequestValidationError)
    async def validation_error(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        # Never echo rejected input; it may contain secrets.
        return error(422, "invalid_request", "Request validation failed.")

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

    async def enforce_rate_limit(_: None = Depends(authenticate)) -> None:
        if not config.requests_per_minute:
            return
        now = time.monotonic()
        while request_times and request_times[0] <= now - 60:
            request_times.popleft()
        if len(request_times) >= config.requests_per_minute:
            from fastapi import HTTPException

            raise HTTPException(status_code=429, detail="Rate limit exceeded")
        request_times.append(now)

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

    @application.post(
        "/v1/chat/completions", dependencies=[Depends(enforce_rate_limit)]
    )
    @application.post("/v1/inference", dependencies=[Depends(enforce_rate_limit)])
    async def inference(payload: InferenceInput, request: Request) -> Response:
        if hasattr(request.state, "parse_started"):
            record("http_parse_auth_validation_ms", request.state.parse_started)
        if (
            payload.max_output_tokens is not None
            and payload.max_output_tokens > config.max_output_tokens
        ):
            return error(
                422,
                "output_limit_exceeded",
                "Requested output limit exceeds the gateway limit.",
            )
        routing = request.app.state.routing
        if routing is None:
            return error(503, "not_ready", "Inference dependencies are not ready.")
        sensitivity_action = {
            "normal": PrivacyAction.ALLOW,
            "confidential": PrivacyAction.LOCAL_ONLY,
            "restricted": PrivacyAction.BLOCK,
        }[payload.sensitivity]
        policy = combine_rules(
            (
                Rule(config.privacy_action, config.allowed_destinations),
                Rule(sensitivity_action, config.allowed_destinations),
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
            )
        inference_request = InferenceRequest(
            payload.model,
            tuple(Message(item.role, item.content) for item in payload.messages),
            payload.stream,
            payload.max_output_tokens or config.max_output_tokens,
            payload.temperature,
        )
        if payload.stream:

            async def response_events() -> AsyncIterator[str]:
                compatible = request.url.path == "/v1/chat/completions"
                created = int(time.time())
                started = time.monotonic()
                completed = False
                failed = False
                try:
                    async with contextlib.aclosing(
                        routing.stream(context, inference_request, policy)
                    ) as events:
                        async for event in events:
                            if compatible:
                                if event.kind == "done":
                                    completed = True
                                    data = {
                                        "id": context.request_id,
                                        "object": "chat.completion.chunk",
                                        "created": created,
                                        "model": payload.model,
                                        "choices": [
                                            {
                                                "index": 0,
                                                "delta": {},
                                                "finish_reason": event.finish_reason,
                                            }
                                        ],
                                    }
                                    yield f"data: {json.dumps(data)}\n\n"
                                    if event.usage is not None:
                                        usage_data = {
                                            "id": context.request_id,
                                            "object": "chat.completion.chunk",
                                            "created": created,
                                            "model": payload.model,
                                            "choices": [],
                                            "usage": _response_usage(event.usage),
                                        }
                                        yield f"data: {json.dumps(usage_data)}\n\n"
                                    yield "data: [DONE]\n\n"
                                    return
                                data = {
                                    "id": context.request_id,
                                    "object": "chat.completion.chunk",
                                    "created": created,
                                    "model": payload.model,
                                    "choices": [
                                        {
                                            "index": 0,
                                            "delta": {"content": event.content},
                                            "finish_reason": None,
                                        }
                                    ],
                                }
                            else:
                                data = {"type": event.kind, "content": event.content}
                                if event.kind == "done":
                                    completed = True
                                    if event.finish_reason != "stop":
                                        data["finish_reason"] = event.finish_reason
                                    if event.usage is not None:
                                        data["usage"] = _response_usage(event.usage)
                            yield f"data: {json.dumps(data)}\n\n"
                except AnalysisOverloaded:
                    failed = True
                    yield 'data: {"error":{"code":"analysis_overloaded","message":"Local analysis capacity is full."}}\n\n'
                except Exception:  # noqa: BLE001 - do not expose adapter errors to clients
                    failed = True
                    yield 'data: {"error":{"code":"stream_failed","message":"Inference stream failed."}}\n\n'
                finally:
                    telemetry.duration_seconds += time.monotonic() - started
                    if completed:
                        telemetry.succeeded += 1
                    elif failed:
                        telemetry.failed += 1
                    else:
                        telemetry.cancelled += 1

            return StreamingResponse(
                response_events(),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache"},
            )
        started = time.monotonic()
        try:
            result = await routing.infer(context, inference_request, policy)
        except AnalysisOverloaded:
            telemetry.failed += 1
            return error(503, "analysis_overloaded", "Local analysis capacity is full.")
        except PrivacyError:
            telemetry.failed += 1
            return error(
                403,
                "privacy_rejected",
                "Request could not be processed under the privacy policy.",
            )
        except RoutingError:
            telemetry.failed += 1
            return error(
                503, "routing_unavailable", "No authorized provider is available."
            )
        except asyncio.CancelledError:
            telemetry.cancelled += 1
            raise
        finally:
            telemetry.duration_seconds += time.monotonic() - started
        telemetry.succeeded += 1
        usage = _response_usage(result.usage)
        if request.url.path == "/v1/chat/completions":
            return JSONResponse(
                {
                    "id": request.state.request_id,
                    "object": "chat.completion",
                    "created": int(time.time()),
                    "model": result.model,
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": result.content},
                            "finish_reason": result.finish_reason,
                        }
                    ],
                    "usage": usage,
                }
            )
        response = {"model": result.model, "content": result.content, "usage": usage}
        if result.finish_reason != "stop":
            response["finish_reason"] = result.finish_reason
        return JSONResponse(response)

    return application


app = create_app()
