"""Matched, zero-network Phase 2 and Phase 3 protocol benchmarks."""

import argparse
import asyncio
import json
import platform
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import httpx
import psutil
from pydantic import SecretStr

from benchmarks.mocks.protocol_provider import RecordingProvider

KINDS = ("openai_compatible", "anthropic", "gemini_native", "gemini")
PROTOCOLS = ("openai", "anthropic", "gemini", "canonical")
PROMPT = "Summarize this review for the contact account at alice@example.com."
SYSTEM = "Reply briefly."


def request(protocol, stream):
    if protocol == "gemini":
        operation = "streamGenerateContent" if stream else "generateContent"
        return (
            f"/v1beta/models/bench:{operation}",
            [(b"x-goog-api-key", b"fixture")],
            {
                "systemInstruction": {"parts": [{"text": SYSTEM}]},
                "contents": [{"role": "user", "parts": [{"text": PROMPT}]}],
                "generationConfig": {"maxOutputTokens": 16, "temperature": 0.2},
            },
        )
    if protocol == "anthropic":
        return (
            "/v1/messages",
            [(b"x-api-key", b"fixture"), (b"anthropic-version", b"2023-06-01")],
            {
                "system": SYSTEM,
                "messages": [{"role": "user", "content": PROMPT}],
                "max_tokens": 16,
                "temperature": 0.2,
                "model": "bench",
                "stream": stream,
            },
        )
    return (
        "/v1/chat/completions" if protocol == "openai" else "/v1/inference",
        [(b"authorization", b"Bearer fixture")],
        {
            "messages": [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": PROMPT},
            ],
            "max_tokens": 16,
            "temperature": 0.2,
            "model": "bench",
            "stream": stream,
        },
    )


def visible(frame):
    if not frame or b"data: " not in frame:
        return False
    data = frame.split(b"data: ", 1)[1]
    if data.strip() == b"[DONE]":
        return False
    value = json.loads(data)
    return bool(
        value.get("content")
        or value.get("delta", {}).get("text")
        or any(choice["delta"].get("content") for choice in value.get("choices", []))
        or any(
            part.get("text")
            for candidate in value.get("candidates", [])
            for part in candidate.get("content", {}).get("parts", [])
        )
    )


async def sample(app, protocol, stream, timings, *, wire=None, strict_stream=True):
    path, headers, payload = wire if wire is not None else request(protocol, stream)
    body = json.dumps(payload).encode()
    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.4"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": path,
        "query_string": b"alt=sse" if protocol == "gemini" and stream else b"",
        "root_path": "",
        "headers": [
            *headers,
            (b"content-type", b"application/json"),
            (b"content-length", str(len(body)).encode()),
        ],
    }
    started = time.perf_counter()
    first = None
    status = None
    received = False
    done = asyncio.Event()
    response = []

    async def receive():
        nonlocal received
        if not received:
            received = True
            return {"type": "http.request", "body": body}
        await done.wait()
        return {"type": "http.disconnect"}

    async def send(message):
        nonlocal first, status
        if message["type"] == "http.response.start":
            status = message["status"]
        elif message["type"] == "http.response.body":
            chunk = message.get("body", b"")
            emitted = time.perf_counter()
            response.append(chunk)
            if stream and first is None and visible(chunk):
                first = (emitted - started) * 1000
            if not message.get("more_body"):
                done.set()

    stages = {}
    token = timings.set(stages)
    try:
        await app(scope, receive, send)
    finally:
        timings.reset(token)
    stages["end_to_end_ms"] = (time.perf_counter() - started) * 1000
    if stream and status == 200:
        if first is None or b"error" in b"".join(response):
            if strict_stream:
                raise RuntimeError("Expected a complete mock stream")
            stages["incomplete_stream_count"] = 1
        if first is not None:
            stages["first_content_ms"] = first
        for key in ("inbound_stream_event_ms", "provider_stream_event_ms"):
            if count := stages.pop(key + "_count", 0):
                stages[key + "_per_event"] = stages[key] / count
    return status, stages


def percentiles(values):
    def quantile(probability):
        return statistics.quantiles(values, n=100, method="inclusive")[
            int(probability * 100) - 1
        ]

    return {
        "n": len(values),
        "p50": round(statistics.median(values), 5),
        "p95": round(quantile(0.95), 5) if len(values) >= 20 else None,
        "p99": round(quantile(0.99), 5) if len(values) >= 100 else None,
    }


async def run(args):
    if args.baseline_src:
        sys.path.insert(0, str(args.baseline_src.resolve()))
    from aegis.adapters.detection import PatternDetector
    from aegis.adapters.http import ProviderConfig, Settings, create_app
    from aegis.adapters.local_models import LocalModelRegistry
    from aegis.application.timing import request_timings

    cases = (
        (("openai", "openai_compatible"),)
        if args.baseline_src
        else tuple((protocol, kind) for protocol in PROTOCOLS for kind in KINDS)
    )
    process = psutil.Process()
    results = []
    for protocol, kind in cases:
        provider = ProviderConfig(
            kind=kind,
            alias="bench",
            destination="fixture",
            api_key=SecretStr("outbound-fixture"),
            provider_model="fixture-text",
            base_url="https://fixture.invalid/v1"
            if kind == "openai_compatible"
            else None,
            streaming=True,
        )
        mock = RecordingProvider(width=97)
        app = create_app(
            Settings(
                api_key=SecretStr("fixture"),
                providers=(provider,),
                routing_strategy="lowest_cost",
                privacy_action="redact",
                allowed_destinations={"fixture"},
                audit_db=None,
                max_concurrent_requests=4,
                max_pending_requests=0,
            ),
            LocalModelRegistry({"horizon": lambda _: PatternDetector()}, {}),
            provider_transport=httpx.MockTransport(mock.handle),
        )
        async with app.router.lifespan_context(app):
            for stream in (False, True):
                for _ in range(8):
                    await sample(app, protocol, stream, request_timings)
                series = defaultdict(list)
                rss_peak = process.memory_info().rss
                cpu_start = time.process_time()
                started = time.perf_counter()
                for index in range(args.samples):
                    status, stages = await sample(
                        app, protocol, stream, request_timings
                    )
                    if status != 200:
                        raise RuntimeError(f"Unexpected mock status: {status}")
                    if "request_parsing_ms" in stages:
                        # Independent work only; AIR/extension are nested in normalization.
                        keys = (
                            "request_parsing_ms",
                            "inbound_normalization_ms",
                            "capability_filter_ms",
                            "outbound_serialization_ms",
                            "response_normalization_ms",
                            "inbound_response_serialization_ms",
                        )
                        stages["translation_sample_ms"] = sum(
                            stages.get(key, 0.0) for key in keys
                        )
                    for stage, duration in stages.items():
                        series[stage].append(duration)
                    if index % 10 == 0:
                        rss_peak = max(rss_peak, process.memory_info().rss)
                    mock.calls.clear()
                elapsed = time.perf_counter() - started
                results.append(
                    {
                        "inbound": protocol,
                        "outbound": kind,
                        "stream": stream,
                        "serial_requests_per_second": round(args.samples / elapsed, 2),
                        "process_cpu_percent_of_one_core": round(
                            (time.process_time() - cpu_start) / elapsed * 100, 2
                        ),
                        "process_sampled_peak_rss_mib": round(rss_peak / 2**20, 2),
                        "latency_ms": {
                            stage: percentiles(values)
                            for stage, values in series.items()
                        },
                    }
                )
            if protocol == "openai" and kind == "openai_compatible":
                mock.delay = 0.02
                before = len(mock.calls)
                started = time.perf_counter()
                burst = await asyncio.gather(
                    *(sample(app, protocol, False, request_timings) for _ in range(32))
                )
                overload = {
                    "concurrent_requests": len(burst),
                    "http_statuses": dict(Counter(status for status, _ in burst)),
                    "upstream_attempts": len(mock.calls) - before,
                    "elapsed_ms": round((time.perf_counter() - started) * 1000, 2),
                }
    return {
        "phase": 2 if args.baseline_src else 3,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "logical_cpus": psutil.cpu_count(),
        "external_inference_calls": 0,
        "results": results,
        "overload": overload,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-src", type=Path)
    parser.add_argument("--samples", type=int, default=150)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.samples < 2:
        parser.error("at least two samples are required")
    result = asyncio.run(run(args))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
