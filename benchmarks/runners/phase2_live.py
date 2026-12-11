"""Metered Gemini calls through the production adapters and FastAPI app."""

import asyncio
import gc
import json
import math
import random
import re
import time
from contextlib import AsyncExitStack, aclosing
from dataclasses import asdict
from decimal import Decimal
from email.utils import parsedate_to_datetime

import httpx
from dotenv import dotenv_values
from pydantic import SecretStr

from aegis.adapters.gemini_provider import GEMINI_BASE_URL, GeminiProvider
from aegis.adapters.http import ProviderConfig, Settings, create_app
from aegis.adapters.openai_provider import parse_usage
from aegis.application.routing import ProviderUnavailable
from aegis.application.timing import request_timings
from aegis.domain.contracts import InferenceRequest, Message, PrivacyAction, Usage
from benchmarks.runners.phase2_data import estimated_cost, stable_id
from benchmarks.runners.request_budget import BudgetStop, WaitForWindow

PLACEHOLDER = re.compile(r"<AEGIS_[a-f0-9]{48}>")


def gemini_key():
    key = dotenv_values(".env").get("GEMINI_API_KEY")
    if not key:
        raise ValueError("GEMINI_API_KEY is not configured in .env")
    return key


async def confirm_models(key, models):
    """Read-only API metadata check; never substitute an unavailable version."""
    async with httpx.AsyncClient(trust_env=False) as client:
        for item in models.values():
            endpoint = (
                f"https://generativelanguage.googleapis.com/v1beta/models/{item['id']}"
            )
            try:
                response = await client.get(endpoint, headers={"x-goog-api-key": key})
                response.raise_for_status()
                metadata = response.json()
            except (httpx.HTTPError, ValueError):
                raise BudgetStop("Gemini read-only model verification failed") from None
            if (
                metadata.get("name") != f"models/{item['id']}"
                or metadata.get("version") != item["version"]
                or "generateContent"
                not in metadata.get("supportedGenerationMethods", ())
            ):
                raise BudgetStop(f"Unverified model or changed version: {item['id']}")


class Capture(httpx.AsyncByteStream):
    def __init__(self, inner, wire):
        self.inner = inner
        self.wire = wire

    async def __aiter__(self):
        async for chunk in self.inner:
            self.wire.body.extend(chunk)
            now = time.perf_counter()
            self.wire.provider_end = now
            if (
                self.wire.job["stream"]
                and self.wire.provider_ttft is None
                and decode_provider(self.wire.body, True)[0]
            ):
                self.wire.provider_ttft = now
            yield chunk

    async def aclose(self):
        await self.inner.aclose()


def decode_provider(body, streaming):
    """Read only recognized response fields; never persist arbitrary error bodies."""
    text = body.decode(errors="replace")
    lines = (
        [
            line[5:].lstrip()
            for line in text.splitlines()
            if line.startswith("data:") and line[5:].strip() != "[DONE]"
        ]
        if streaming
        else [text]
    )
    usage, actual_model = None, None
    output = []
    for line in lines:
        try:
            data = json.loads(line)
            usage = parse_usage(data.get("usage")) or usage
            if isinstance(data.get("model"), str):
                actual_model = data["model"]
            for choice in data.get("choices", ()):
                part = choice.get("delta" if streaming else "message", {}).get(
                    "content"
                )
                if isinstance(part, str):
                    output.append(part)
        except (ValueError, TypeError, AttributeError):
            continue
    return "".join(output), usage, actual_model


def retry_after(headers):
    value = headers.get("retry-after")
    if value is None:
        return None
    try:
        seconds = float(value)
    except ValueError:
        try:
            seconds = parsedate_to_datetime(value).timestamp() - time.time()
        except (TypeError, ValueError, OverflowError):
            return None
    return max(seconds, 0) if math.isfinite(seconds) else None


def stream_shape(body):
    """Summarize the provider's SSE envelope without storing arbitrary text."""
    frames = []
    for line in body.decode(errors="replace").splitlines():
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            frames.append({"done": True})
            continue
        try:
            payload = json.loads(data)
            choices = payload["choices"]
            for choice in choices:
                finish = choice.get("finish_reason")
                delta = choice.get("delta") or {}
                frame = {
                    "finish": finish
                    if finish in (None, "stop", "length", "content_filter")
                    else "other",
                    "content": isinstance(delta.get("content"), str),
                    "role": "role" in delta,
                    "reasoning_content": "reasoning_content" in delta,
                    "additional_delta_fields": len(
                        set(delta) - {"content", "role", "reasoning_content"}
                    ),
                    "tool_calls": bool(delta.get("tool_calls")),
                    "function_call": bool(delta.get("function_call")),
                    "refusal": bool(delta.get("refusal")),
                    "usage": payload.get("usage") is not None,
                }
                if not frames or frames[-1] != frame:
                    frames.append(frame)
            if not choices:
                frames.append(
                    {"empty_choices": True, "usage": payload.get("usage") is not None}
                )
        except (ValueError, KeyError, TypeError, AttributeError):
            frames.append({"invalid": True})
    return frames[:20]


class MeteredTransport(httpx.AsyncBaseTransport):
    def __init__(self, budget, limits, config, inner=None):
        self.budget = budget
        self.limits = limits
        self.config = config
        self.inner = inner if inner is not None else httpx.AsyncHTTPTransport(retries=0)
        self.job = None
        self.reset()

    def reset(self, job=None):
        self.job = job
        self.attempt = None
        self.status = None
        self.retry_after = None
        self.payload = None
        self.body = bytearray()
        self.provider_start = None
        self.header_time = None
        self.provider_end = None
        self.provider_ttft = None
        self.first_visible = None
        self.stop = None

    async def handle_async_request(self, request):
        if self.job is not None and self.job.get("expected_status"):
            raise ProviderUnavailable(
                "Negative control attempted an outbound call", retryable=False
            )
        if self.attempt is not None:
            raise ProviderUnavailable(
                "No benchmark fallback was scheduled", retryable=False
            )
        if (
            self.job is None
            or request.method != "POST"
            or str(request.url) != GEMINI_BASE_URL + "/chat/completions"
        ):
            raise BudgetStop("Out-of-plan outbound request was prevented")
        payload = json.loads(await request.aread())
        allowed_models = (
            {self.job["model"]}
            if self.job["model"] != "auto"
            else {item["id"] for item in self.config["models"].values()}
        )
        generation = self.config["generation"]
        if (
            payload["model"] not in allowed_models
            or set(payload)
            - {
                "model",
                "messages",
                "stream",
                "stream_options",
                "max_tokens",
                "temperature",
            }
            or payload.get("max_tokens") != generation["max_output_tokens"]
            or payload.get("temperature") != generation["temperature"]
        ):
            raise BudgetStop("Unapproved model or generation settings")
        tokens = (
            32
            + generation["max_output_tokens"]
            + sum(
                8 + len(message["content"].encode()) for message in payload["messages"]
            )
        )
        try:
            self.attempt = self.budget.reserve(
                self.job["id"],
                self.job["stage"],
                payload["model"],
                tokens,
                self.limits,
                self.config["experiment"]["max_attempts_per_request"],
                payload_id=stable_id(payload),
            )
        except (WaitForWindow, BudgetStop) as stop:
            self.stop = stop
            raise
        self.payload = payload
        request.headers["accept-encoding"] = "identity"
        request.extensions["timeout"] = httpx.Timeout(60, connect=10).as_dict()
        self.provider_start = time.perf_counter()
        response = await self.inner.handle_async_request(request)
        self.header_time = time.perf_counter()
        self.status = response.status_code
        self.retry_after = retry_after(response.headers)
        if response.is_stream_consumed:
            self.body.extend(response.content)
            self.provider_end = self.header_time
            if self.job["stream"] and decode_provider(self.body, True)[0]:
                self.provider_ttft = self.header_time
        else:
            response.stream = Capture(response.stream, self)
        return response

    async def aclose(self):
        # One process owns the shared transport; child clients do not close it.
        pass

    def observe_gateway(self, app):
        async def instrument(scope, receive, send):
            async def observe(message):
                if (
                    scope["method"] == "POST"
                    and self.job is not None
                    and self.job["stream"]
                    and self.first_visible is None
                    and message["type"] == "http.response.body"
                    and decode_provider(message.get("body", b""), True)[0]
                ):
                    self.first_visible = time.perf_counter()
                await send(message)

            await app(scope, receive, observe)

        return instrument


def make_settings(key, config, variant, client_key):
    providers = []
    for tier, item in config["models"].items():
        for alias in (item["id"], "auto"):
            input_price = Decimal(str(item["input_per_million"]))
            output_price = Decimal(str(item["output_per_million"]))
            providers.append(
                ProviderConfig(
                    alias=alias,
                    destination="gemini",
                    provider_model=item["id"],
                    kind="gemini",
                    streaming=True,
                    stream_usage=True,
                    tier=tier,
                    api_key=SecretStr(key),
                    input_price=input_price,
                    output_price=output_price,
                    input_cost_per_million=input_price,
                    output_cost_per_million=output_price,
                )
            )
    return Settings(
        api_key=SecretStr(client_key),
        providers=tuple(providers),
        privacy_action=PrivacyAction(variant),
        allowed_destinations=frozenset({"gemini"}),
        max_output_tokens=config["generation"]["max_output_tokens"],
        confidential_terms=("Velvet Gable Zephyr",),
        provider_retries=0,
        request_timeout_seconds=90,
        max_concurrent_requests=1,
        max_pending_requests=0,
    )


async def gateway_request(client, job, generation, client_key):
    content = ""
    usage = None
    finish = None
    first_visible = None
    started = time.perf_counter()
    async with client.stream(
        "POST",
        "/v1/chat/completions",
        headers={"Authorization": f"Bearer {client_key}"}
        if job.get("authorized", True)
        else {},
        json={
            "model": job["model"],
            "messages": job["messages"],
            "stream": job["stream"],
            "sensitivity": job.get("sensitivity", "normal"),
            **generation,
        },
    ) as response:
        if response.status_code != 200:
            return {"gateway_status": response.status_code, "complete": False}
        if not job["stream"]:
            data = json.loads(await response.aread())
            choice = data["choices"][0]
            return {
                "gateway_status": 200,
                "complete": True,
                "content": choice["message"]["content"],
                "finish_reason": choice["finish_reason"],
                "usage": data["usage"],
            }
        async for line in response.aiter_lines():
            if line == "data: [DONE]":
                return {
                    "gateway_status": 200,
                    "complete": finish is not None,
                    "content": content,
                    "usage": usage,
                    "finish_reason": finish,
                    "first_visible_ms": first_visible,
                }
            if line.startswith("data: "):
                data = json.loads(line[6:])
                for choice in data.get("choices", ()):
                    piece = choice["delta"].get("content", "")
                    if piece and first_visible is None:
                        first_visible = (time.perf_counter() - started) * 1000
                    content += piece
                    finish = choice["finish_reason"] or finish
                usage = data.get("usage") or usage
        return {
            "gateway_status": 200,
            "complete": False,
            "partial_output": bool(content),
        }


async def direct_request(provider, job, generation):
    request = InferenceRequest(
        job["model"],
        tuple(Message(**m) for m in job["messages"]),
        job["stream"],
        **generation,
    )
    if not job["stream"]:
        result = await provider.infer(request)
        return {
            "complete": True,
            "content": result.content,
            "finish_reason": result.finish_reason,
        }
    content = ""
    started = time.perf_counter()
    first_visible = None
    async with aclosing(provider.stream(request)) as events:
        async for event in events:
            if event.kind == "done":
                return {
                    "complete": True,
                    "content": content,
                    "finish_reason": event.finish_reason,
                    "first_visible_ms": first_visible,
                }
            if first_visible is None:
                first_visible = (time.perf_counter() - started) * 1000
            content += event.content
    return {"complete": False, "partial_output": bool(content)}


async def run_jobs(jobs, key, config, budget, limits, *, transport=None):
    try:
        import psutil
    except ModuleNotFoundError:
        process = None
    else:
        process = psutil.Process()
    wire = MeteredTransport(budget, limits, config, transport)
    client_key = "phase2-in-process-client"
    apps = {}
    pricing = {item["id"]: item for item in config["models"].values()}
    try:
        async with AsyncExitStack() as stack:
            direct = await stack.enter_async_context(
                httpx.AsyncClient(transport=wire, timeout=60)
            )
            gateway_stack = await stack.enter_async_context(AsyncExitStack())
            provider = GeminiProvider(key, direct, stream_usage=True)
            for job in jobs:
                if budget.get(job["id"]) is not None:
                    continue
                prior = budget.attempts(job["id"])
                if prior and prior[-1]["state"] not in {"quota", "retryable"}:
                    continue
                if len(prior) >= config["experiment"]["max_attempts_per_request"]:
                    continue
                if not job.get("direct") and job["variant"] not in apps:
                    if apps:
                        # One ONNX stack at a time: retaining both policy variants
                        # can exceed the host's available commit/page-file limit.
                        await gateway_stack.aclose()
                        apps.clear()
                        app = client = None
                        gc.collect()
                    startup = time.perf_counter()
                    app = create_app(
                        make_settings(key, config, job["variant"], client_key),
                        provider_transport=wire,
                    )
                    await gateway_stack.enter_async_context(
                        app.router.lifespan_context(app)
                    )
                    client = await gateway_stack.enter_async_context(
                        httpx.AsyncClient(
                            transport=httpx.ASGITransport(
                                app=wire.observe_gateway(app)
                            ),
                            base_url="http://phase2.local",
                        )
                    )
                    readiness = await client.get("/ready")
                    if readiness.status_code != 200:
                        code = readiness.json().get("error", {}).get("code", "unknown")
                        raise BudgetStop(f"Local gateway is not ready: {code}")
                    apps[job["variant"]] = (
                        client,
                        (time.perf_counter() - startup) * 1000,
                    )
                while True:
                    wire.reset(job)
                    started = time.perf_counter()
                    cpu_started = time.process_time()
                    outcome = {"complete": False}
                    components = {}
                    timing_token = request_timings.set(components)
                    try:
                        if job.get("direct"):
                            outcome = await direct_request(
                                provider, job, config["generation"]
                            )
                        else:
                            client, startup_ms = apps[job["variant"]]
                            outcome = await gateway_request(
                                client, job, config["generation"], client_key
                            )
                            outcome["startup_ms"] = startup_ms
                        if wire.stop is not None:
                            raise wire.stop
                    except (WaitForWindow, BudgetStop) as stop:
                        if isinstance(stop, WaitForWindow):
                            await asyncio.sleep(stop.seconds)
                            continue
                        raise
                    except (
                        httpx.HTTPError,
                        ProviderUnavailable,
                        ValueError,
                        KeyError,
                        TypeError,
                    ) as exc:
                        outcome["error_type"] = type(exc).__name__
                    finally:
                        request_timings.reset(timing_token)
                    elapsed = (time.perf_counter() - started) * 1000
                    resources = {
                        "process_cpu_ms": (time.process_time() - cpu_started) * 1000,
                        "process_rss_bytes": process.memory_info().rss
                        if process
                        else None,
                    }
                    raw, usage, actual_model = decode_provider(wire.body, job["stream"])
                    # These zero-attempt controls still checkpoint their local result.
                    if wire.attempt is None:
                        budget.save(
                            job["id"],
                            dict(job)
                            | outcome
                            | {
                                "latency_ms": elapsed,
                                "attempts": 0,
                                "provider_model": None,
                                **resources,
                                "control_passed": bool(job.get("expected_status"))
                                and job["expected_status"]
                                == outcome.get("gateway_status"),
                            },
                        )
                        break
                    cost_usage = asdict(usage) if usage is not None else None
                    status = wire.status
                    if status == 429:
                        budget.finish(
                            wire.attempt, "quota", status, cost_usage, elapsed
                        )
                        raise BudgetStop(
                            "Gemini returned HTTP 429; no further attempts until Pacific midnight"
                        )
                    should_retry = (
                        status is not None
                        and (status >= 500 or status == 408)
                        and not raw
                        # Re-entering a tokenizing gateway creates a new request
                        # vault, so the benchmark must not retry that payload.
                        and (job.get("direct") or job["variant"] == "redact")
                    )
                    history = budget.attempts(job["id"])
                    if (
                        should_retry
                        and len(history)
                        < config["experiment"]["max_attempts_per_request"]
                    ):
                        delay = max(
                            wire.retry_after or 0,
                            random.uniform(0.25, min(8, 2 ** len(history))),
                        )
                        budget.finish(
                            wire.attempt,
                            "retryable",
                            status,
                            cost_usage,
                            elapsed,
                            cooldown_seconds=delay,
                        )
                        if delay > 60:
                            raise BudgetStop(
                                "Provider retry window exceeds this session's wait limit"
                            )
                        await asyncio.sleep(delay)
                        continue
                    model = wire.payload["model"]
                    costs = [
                        estimated_cost(
                            parse_ledger_usage(item["usage"]), pricing[item["model"]]
                        )
                        for item in history[:-1]
                    ]
                    costs.append(estimated_cost(usage, pricing[model]))
                    record = (
                        dict(job)
                        | outcome
                        | {
                            "provider_model": model,
                            "reported_model": actual_model,
                            "outbound_messages": wire.payload["messages"],
                            "provider_output": raw if outcome["complete"] else None,
                            "usage": cost_usage,
                            **resources,
                            "latency_ms": elapsed,
                            "components_ms": components,
                            "provider_ms": (
                                (wire.provider_end or time.perf_counter())
                                - wire.provider_start
                            )
                            * 1000,
                            "provider_ttft_ms": (
                                wire.provider_ttft - wire.provider_start
                            )
                            * 1000
                            if wire.provider_ttft
                            else None,
                            "first_visible_ms": (wire.first_visible - started) * 1000
                            if wire.first_visible
                            else outcome.get("first_visible_ms")
                            if job.get("direct")
                            else None,
                            "response_headers_ms": (
                                wire.header_time - wire.provider_start
                            )
                            * 1000
                            if wire.header_time
                            else None,
                            "gateway_pre_provider_ms": (wire.provider_start - started)
                            * 1000,
                            "provider_status": status,
                            "stream_shape": stream_shape(wire.body)
                            if job["stream"]
                            else None,
                            "attempts": len(history),
                            "finish_reason": outcome.get("finish_reason"),
                            "truncated": outcome.get("finish_reason") == "length",
                            "known_estimated_cost_usd": sum(
                                c for c in costs if c is not None
                            ),
                            "estimated_cost_usd": sum(costs)
                            if all(c is not None for c in costs)
                            else None,
                            "missing_usage_attempts": sum(c is None for c in costs),
                            "actual_expenditure_usd": 0,
                        }
                    )
                    budget.finish(
                        wire.attempt,
                        "complete" if outcome["complete"] else "failed",
                        status,
                        cost_usage,
                        elapsed,
                        checkpoint=(job["id"], record),
                    )
                    break
    finally:
        await wire.inner.aclose()


def parse_ledger_usage(data):
    return Usage(**data) if data is not None else None
