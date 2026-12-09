"""Closed-loop HTTP load against Aegis with real CPU models and a local TLS mock."""

import argparse
import asyncio
import contextvars
import functools
import json
import os
import socket
import ssl
import tempfile
import time
from contextlib import AsyncExitStack, asynccontextmanager, contextmanager
from pathlib import Path
from threading import Lock
from unittest.mock import patch

import httpx
import psutil
import uvicorn
from pydantic import SecretStr

from aegis.adapters.bounded_executor import BoundedExecutor
from aegis.adapters.http import ProviderConfig, Settings, create_app
from aegis.adapters.openai_provider import OpenAICompatibleProvider
from aegis.adapters.switchyard_router import SwitchyardRouter
from aegis.adapters.tamarillo import TamarilloClassifier
from aegis.application.ports import AnalysisOverloaded
from aegis.application.privacy import PrivacyProcessor
from aegis.application.routing import RoutingService
from aegis.domain.contracts import PrivacyAction
from benchmarks.mocks.provider import create_mock
from benchmarks.runners.common import metadata, ratio, summary, write_json
from benchmarks.runners.local_tls import generate

MARKERS = contextvars.ContextVar("benchmark_request", default=None)
CLIENTS = (1, 2, 4, 8, 16, 32)
STAGES = (
    "queue_ms",
    "privacy_ms",
    "classification_ms",
    "switchyard_ms",
    "upstream_http_ms",
    "native_queue_ms",
    "native_compute_ms",
    "privacy_native_queue_ms",
    "classifier_native_queue_ms",
)
PROMPT = "Please extract the project status: the work is on schedule. Contact sample@example.invalid."
AUTH = {"Authorization": "Bearer offline-benchmark-key"}


def now():
    return time.perf_counter() * 1000


def observe(stage, elapsed):
    record = MARKERS.get()
    if record is not None:
        record[stage] = record.get(stage, 0.0) + elapsed


def tag_overload():
    record = MARKERS.get()
    if record is not None:
        record["overload"] = True


def timed(method, name):
    @functools.wraps(method)
    async def call(*args, **kwargs):
        start = now()
        try:
            return await method(*args, **kwargs)
        except AnalysisOverloaded:
            tag_overload()
            raise
        finally:
            observe(name, now() - start)

    return call


class Resources:
    def __init__(self):
        self.lock = Lock()
        self.outstanding = 0
        self.reset_peaks()

    def reset_peaks(self):
        with self.lock:
            self.native_peak = self.outstanding
            self.admitted_peak = 0

    def finish_native(self, future):
        with self.lock:
            self.outstanding -= 1


@contextmanager
def instrument(resources):
    original_admit = RoutingService._admit
    original_stream = OpenAICompatibleProvider.stream
    original_submit = BoundedExecutor.submit

    def submit(self, function, *args, **kwargs):
        enqueued = now()
        record = MARKERS.get()
        owner_name = type(getattr(function, "__self__", None)).__name__
        kind = "classifier" if owner_name == "TamarilloClassifier" else "privacy"

        def run():
            started = now()
            try:
                return function(*args, **kwargs)
            finally:
                if record is not None:
                    finished = now()
                    with resources.lock:
                        for stage, elapsed in (
                            ("native_queue_ms", started - enqueued),
                            (f"{kind}_native_queue_ms", started - enqueued),
                            ("native_compute_ms", finished - started),
                        ):
                            record[stage] = record.get(stage, 0.0) + elapsed

        future = original_submit(self, run)
        with resources.lock:
            resources.outstanding += 1
            resources.native_peak = max(resources.native_peak, resources.outstanding)
        future.add_done_callback(resources.finish_native)
        return future

    @asynccontextmanager
    async def admit(self):
        started = now()
        resources.admitted_peak = max(
            resources.admitted_peak, min(self._admission_limit, self._admitted + 1)
        )
        try:
            async with original_admit(self):
                observe("queue_ms", now() - started)
                yield
        except AnalysisOverloaded:
            tag_overload()
            raise

    async def stream(self, request):
        # Count only time awaiting the adapter, not time spent serializing/consuming events.
        events = original_stream(self, request)
        try:
            while True:
                started = now()
                try:
                    event = await anext(events)
                except StopAsyncIteration:
                    return
                finally:
                    observe("upstream_http_ms", now() - started)
                yield event
        finally:
            started = now()
            await events.aclose()
            observe("upstream_http_ms", now() - started)

    with (
        patch.object(BoundedExecutor, "submit", submit),
        patch.object(RoutingService, "_admit", admit),
        patch.object(
            PrivacyProcessor, "prepare", timed(PrivacyProcessor.prepare, "privacy_ms")
        ),
        patch.object(
            TamarilloClassifier,
            "classify_distribution",
            timed(TamarilloClassifier.classify_distribution, "classification_ms"),
        ),
        patch.object(
            SwitchyardRouter, "order", timed(SwitchyardRouter.order, "switchyard_ms")
        ),
        patch.object(
            OpenAICompatibleProvider,
            "infer",
            timed(OpenAICompatibleProvider.infer, "upstream_http_ms"),
        ),
        patch.object(OpenAICompatibleProvider, "stream", stream),
    ):
        yield


def observe_gateway(app, timers):
    async def asgi(scope, receive, send):
        headers = dict(scope.get("headers", []))
        key = headers.get(b"x-validation-sample", b"").decode("ascii")
        record = timers.get(key)
        token = MARKERS.set(record)
        started = now()

        # Publish server latency before forwarding the final body frame.
        async def measured_send(event):
            if (
                record is not None
                and event["type"] == "http.response.body"
                and not event.get("more_body", False)
            ):
                record["server_ms"] = now() - started
            await send(event)

        try:
            await app(scope, receive, measured_send)
        finally:
            MARKERS.reset(token)

    return asgi


@asynccontextmanager
async def serve(app, cert=None, key=None):
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
        listener.listen(256)
        server = uvicorn.Server(
            uvicorn.Config(
                app,
                access_log=False,
                log_level="warning",
                lifespan="on",
                ssl_certfile=str(cert) if cert else None,
                ssl_keyfile=str(key) if key else None,
            )
        )
        task = asyncio.create_task(server.serve(sockets=[listener]))
        try:
            async with asyncio.timeout(45):
                while not server.started:
                    if task.done():
                        task.result()
                        raise RuntimeError("Local test server did not start")
                    await asyncio.sleep(0.02)
            yield f"{'https' if cert else 'http'}://127.0.0.1:{port}"
        finally:
            server.should_exit = True
            await task


def gateway_settings(origin, args):
    providers = tuple(
        ProviderConfig(
            alias="bench",
            destination="local-fixture",
            provider_model=model,
            tier=tier,
            base_url=origin + "/v1",
            api_key=SecretStr("offline-provider-fixture"),
            streaming=True,
            stream_usage=True,
        )
        for tier, model in (("efficient", "mock-small"), ("capable", "mock-large"))
    )
    return Settings(
        api_key=SecretStr("offline-benchmark-key"),
        providers=providers,
        routing_strategy="switchyard",
        privacy_action=PrivacyAction.REDACT,
        allowed_destinations=frozenset({"local-fixture"}),
        max_concurrent_requests=8,
        max_pending_requests=8,
        analysis_workers=args.workers,
        analysis_pending_jobs=16,
        classifier_analysis_workers=args.classifier_workers,
        privacy_model_threads=args.privacy_threads,
        classifier_model_threads=args.classifier_threads,
    )


async def request(
    client, origin, stream, gateway, identifier, timers, prompts=(PROMPT,)
):
    payload = {
        "model": "bench" if gateway else "mock-small",
        "stream": stream,
        "messages": [{"role": "user", "content": prompt} for prompt in prompts],
    }
    if stream and not gateway:
        payload["stream_options"] = {"include_usage": True}
    data = timers[identifier] = {}
    start = now()
    ttft = None
    status, error = 0, None
    try:
        async with client.stream(
            "POST",
            origin + "/v1/chat/completions",
            json=payload,
            headers={**AUTH, "x-validation-sample": identifier},
        ) as response:
            status = response.status_code
            if response.is_success and stream:
                done = False
                async for line in response.aiter_lines():
                    if not line.startswith("data: "):
                        continue
                    value = line.removeprefix("data: ")
                    if value == "[DONE]":
                        done = True
                        continue
                    event = json.loads(value)
                    if "error" in event:
                        error = event["error"]["code"]
                    for choice in event.get("choices", []):
                        if choice.get("delta", {}).get("content") and ttft is None:
                            ttft = now() - start
                if not done and error is None:
                    error = "missing_done"
            else:
                await response.aread()
                if not response.is_success:
                    error = (
                        response.json().get("error", {}).get("code") or f"http_{status}"
                    )
    except (httpx.HTTPError, ValueError):
        error = "transport_or_protocol_error"
    finally:
        timers.pop(identifier)
    if error == "analysis_overloaded":
        data["overload"] = True
    if "server_ms" in data and "upstream_http_ms" in data:
        data["gateway_overhead_ms"] = max(
            0, data["server_ms"] - data["upstream_http_ms"]
        )
    return {
        **data,
        "status": status,
        "error": error,
        "stream": stream,
        "message_count": len(prompts),
        "latency_ms": now() - start,
        "ttft_ms": ttft,
    }


async def load(client, origin, profile, clients, seconds, gateway, timers, mixed):
    process = psutil.Process()
    cpu = time.process_time()
    started = now()
    deadline = started + seconds * 1000
    rss = [process.memory_info().rss]

    async def ram_samples():
        while True:
            await asyncio.sleep(0.025)
            rss.append(process.memory_info().rss)

    async def worker(index):
        rows = []
        while len(rows) < (1 if profile != "sustained" else 4) or (
            profile == "sustained" and now() < deadline
        ):
            identifier = f"{index}-{len(rows)}"
            prompts = (
                ("For context: the ticket was reviewed and remains open. " * 15, PROMPT)
                if mixed
                and (index + len(rows) // 2) % 6 == 0
                and profile == "sustained"
                else (PROMPT,)
            )
            rows.append(
                await request(
                    client,
                    origin,
                    (index + len(rows)) % 2 == 1,
                    gateway,
                    identifier,
                    timers,
                    prompts,
                )
            )
        return rows

    ram = asyncio.create_task(ram_samples())
    try:
        raw = [
            row
            for batch in await asyncio.gather(
                *(worker(index) for index in range(clients))
            )
            for row in batch
        ]
    finally:
        ram.cancel()
        await asyncio.gather(ram, return_exceptions=True)
    duration_s = (now() - started) / 1000
    successes = [
        row for row in raw if 200 <= row["status"] < 300 and row["error"] is None
    ]
    return {
        "target": "gateway" if gateway else "direct_mock",
        "profile": profile,
        "clients": clients,
        "requests": len(raw),
        "successes": len(successes),
        "duration_s": duration_s,
        "attempt_rps": len(raw) / duration_s,
        "success_rps": len(successes) / duration_s,
        "error_rate": 1 - ratio(len(successes), len(raw)),
        "overload_rate": ratio(
            sum(row.get("overload", False) for row in raw), len(raw)
        ),
        "latency_ms": summary([row["latency_ms"] for row in successes]),
        "ttft_ms": summary(
            [row["ttft_ms"] for row in successes if row["ttft_ms"] is not None]
        ),
        "stages": {
            stage: summary([row[stage] for row in successes if stage in row])
            for stage in (*STAGES, "gateway_overhead_ms")
        },
        "initial_rss_bytes": rss[0],
        "final_rss_bytes": process.memory_info().rss,
        "peak_sampled_rss_bytes": max(*rss, process.memory_info().rss),
        "cpu_percent_one_core": (time.process_time() - cpu) * 100 / duration_s,
        "raw": raw,
    }


async def main(args):
    fixture = create_mock(delay=args.delay_ms / 1000)
    timers = {}
    resources = Resources()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as directory:
        cert, key = generate(Path(directory))
        verify = ssl.create_default_context(cafile=str(cert))
        async with AsyncExitStack() as stack:
            stack.enter_context(
                patch.dict(
                    os.environ, {"SSL_CERT_FILE": str(cert), "NO_PROXY": "127.0.0.1"}
                )
            )
            stack.enter_context(instrument(resources))
            direct = await stack.enter_async_context(serve(fixture, cert, key))
            app = observe_gateway(create_app(gateway_settings(direct, args)), timers)
            gateway = await stack.enter_async_context(serve(app))
            client = await stack.enter_async_context(
                httpx.AsyncClient(
                    verify=verify,
                    trust_env=False,
                    timeout=30,
                    limits=httpx.Limits(
                        max_connections=80, max_keepalive_connections=80
                    ),
                )
            )
            assert (await client.get(gateway + "/ready")).status_code == 200
            for index in range(8):
                for origin, is_gateway in ((direct, False), (gateway, True)):
                    warm = await request(
                        client, origin, index % 2 == 0, is_gateway, "warm", timers
                    )
                    assert warm["error"] is None, warm
            report = {
                "environment": metadata(),
                "mock_delay_ms": args.delay_ms,
                "streaming_extra_configured_ms": args.delay_ms / 2,
                "idle_rss_bytes": psutil.Process().memory_info().rss,
                "workload": {
                    "prompt_characters": len(PROMPT),
                    "max_running": 8,
                    "max_pending": 8,
                    "model_workers": args.workers,
                    "classifier_workers": args.classifier_workers,
                    "privacy_model_threads": args.privacy_threads,
                    "classifier_model_threads": args.classifier_threads,
                    "mixed_conversations": args.mixed,
                    "pending_model_jobs": 16,
                    "minimum_sustained_seconds": args.seconds,
                    "usage_tokens": [32, 8],
                    "driver_and_mock_share_process": True,
                },
                "scenarios": [],
            }
            scenarios = [("sustained", level) for level in args.clients] + [
                ("burst", 8),
                ("saturation", 32),
                ("recovery", 1),
            ]
            for index, (profile, count) in enumerate(scenarios):
                order = [(direct, False), (gateway, True)]
                if index % 2:
                    order.reverse()
                for origin, is_gateway in order:
                    resources.reset_peaks()
                    result = await load(
                        client,
                        origin,
                        profile,
                        count,
                        args.seconds,
                        is_gateway,
                        timers,
                        args.mixed,
                    )
                    if is_gateway:
                        result["peak_admitted"] = resources.admitted_peak
                        result["peak_native_outstanding"] = resources.native_peak
                        assert resources.admitted_peak <= 16
                        assert resources.native_peak <= args.workers + 16
                    report["scenarios"].append(result)
                    write_json(args.output, report)
                    print(
                        f"{result['target']} {profile} {count}: {result['successes']}/{result['requests']}",
                        flush=True,
                    )
            saturation = next(
                item
                for item in report["scenarios"]
                if item["target"] == "gateway" and item["profile"] == "saturation"
            )
            recovery = next(
                item
                for item in report["scenarios"]
                if item["target"] == "gateway" and item["profile"] == "recovery"
            )
            assert saturation["overload_rate"] > 0 and recovery["error_rate"] == 0, (
                "Gateway did not demonstrate rejection and recovery"
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seconds", type=float, default=4)
    parser.add_argument("--delay-ms", type=float, default=25)
    parser.add_argument(
        "--clients", type=int, nargs="+", choices=CLIENTS, default=CLIENTS
    )
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--classifier-workers", type=int, default=0)
    parser.add_argument("--privacy-threads", type=int, default=1)
    parser.add_argument("--classifier-threads", type=int, default=1)
    parser.add_argument("--mixed", action="store_true")
    args = parser.parse_args()
    if args.seconds <= 0 or args.delay_ms < 0:
        parser.error("seconds must be positive and delay cannot be negative")
    asyncio.run(main(args))
