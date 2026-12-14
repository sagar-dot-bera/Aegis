"""Matched mixed-protocol gateway ablations and a short mock-backed soak."""

import argparse
import asyncio
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import httpx
import psutil
from pydantic import SecretStr

from benchmarks.mocks.protocol_provider import RecordingProvider
from benchmarks.runners.phase3_protocols import PROTOCOLS, request, sample


def wire(protocol, stream, index):
    path, headers, body = request(protocol, stream)
    notes = "The synthetic station logged an ordinary reading. "
    body_text = (
        f"Name a color. Ref {index % 8}.",
        f"Summarize in one sentence: {notes * 38}",
        "Compare the assumptions and justify the result after reordering. "
        + notes * 38,
        "What was ambiguous above?",
        "The contact is fixture@example.invalid; the alternate is test@example.test.",
        "Does the notice announce a cancellation or a postponement?",
    )[index % 6]
    history = (
        [("user", notes), ("assistant", "The reading is in range.")]
        if index % 6 == 3
        else []
    )
    messages = [*history, ("user", body_text)]
    if protocol == "gemini":
        body["contents"] = [
            {
                "role": "model" if role == "assistant" else role,
                "parts": [{"text": text}],
            }
            for role, text in messages
        ]
    else:
        body["messages"] = [
            {"role": role, "content": text}
            for role, text in (
                [("system", "Reply briefly.")] if protocol != "anthropic" else []
            )
            + messages
        ]
    return path, headers, body


async def run(args):
    if args.baseline_src:
        sys.path.insert(0, str(args.baseline_src.resolve()))
    from aegis.adapters.http import ProviderConfig, Settings, create_app
    from aegis.application.timing import measure, request_timings
    from benchmarks.runners.common import metadata, summary, write_json

    continuous = {"routing_strategy": "threshold"}
    selected = {"input_strategy": "latest_user_with_context"}
    head_tail = {"input_strategy": "head_tail", "trust_truncated": True}
    bypass = {"long_context_bypass": True, "skip_single_tier": True}
    detection = {"enabled": True}
    arms = {
        "P0_phase3": {},
        "P0_phase4_defaults": {},
        "P1_continuous": continuous,
        "P2_input_selection": continuous | {"complexity": selected},
        "P3_trusted_head_tail": continuous | {"complexity": head_tail},
        "P4_bypass_skip": continuous | {"complexity": bypass},
        "P5_estimates": {"cost_mode": "provider_aware"},
        "P6_contextual": {"contextual_privacy": True},
        "P7_detection_cache": {"performance": {"detection_cache": detection}},
        "P8_complexity_cache": {"performance": {"complexity_cache": detection}},
        "P9_combined_experimental": continuous
        | {
            "complexity": selected | bypass,
            "cost_mode": "provider_aware",
            "contextual_privacy": True,
            "performance": {
                "detection_cache": detection,
                "complexity_cache": detection,
            },
        },
    }
    chosen = (
        ["P0_phase3"]
        if args.baseline_src
        else [arm for arm in arms if arm != "P0_phase3"]
    )
    process = psutil.Process()
    results = {
        "environment": metadata(),
        "external_inference_calls": 0,
        "batches": args.batches,
        "requested_soak_seconds": args.soak_seconds,
        "arms": {},
    }

    async def evaluate_arm(arm):
        print(arm, flush=True)
        mock = RecordingProvider(width=97)
        mock.delay = 0.005
        providers = tuple(
            ProviderConfig(
                kind="openai_compatible",
                alias="bench",
                destination="fixture",
                tier=tier,
                api_key=SecretStr("fixture-only"),
                provider_model=tier,
                base_url="https://fixture.invalid/v1",
                streaming=True,
                input_price=price,
                output_price=price,
                input_cost_per_million=price,
                output_cost_per_million=price,
            )
            for tier, price in (("efficient", 1), ("capable", 2))
        )
        config = {
            "api_key": SecretStr("fixture"),
            "providers": providers,
            "routing_strategy": "switchyard",
            "privacy_action": "redact",
            "allowed_destinations": {"fixture"},
            "audit_db": None,
            "max_concurrent_requests": 8,
            "max_pending_requests": 8,
            "model_dir": args.models / "horizon",
            "classifier_dir": args.models / "tamarillo",
        } | arms[arm]
        if not args.baseline_src:
            config["performance"] = {"max_ingress_requests": 16} | config.get(
                "performance", {}
            )

        async def record_transport(request):
            with measure("mock_transport_ms"):
                return await mock.handle(request)

        app = create_app(
            Settings(**config), provider_transport=httpx.MockTransport(record_transport)
        )

        async def batch(width, offset):
            async def send(index):
                protocol = PROTOCOLS[index % len(PROTOCOLS)]
                stream = bool(index // len(PROTOCOLS) % 2)
                return await sample(
                    app,
                    protocol,
                    stream,
                    request_timings,
                    wire=wire(protocol, stream, index),
                    strict_stream=False,
                )

            return await asyncio.gather(
                *(send(i) for i in range(offset, offset + width))
            )

        async def trial(concurrency, minimum_batches, seconds=0):
            status, models = Counter(), Counter()
            durations = defaultdict(list)
            memory = [process.memory_info().rss]
            cpu, started = time.process_time(), time.perf_counter()
            batches, success, incomplete = 0, 0, 0
            while batches < minimum_batches or time.perf_counter() - started < seconds:
                for code, stages in await batch(
                    concurrency, (batches * concurrency) % 24
                ):
                    status[code] += 1
                    for key, value in stages.items():
                        durations[key].append(value)
                    failed_stream = int(stages.get("incomplete_stream_count", 0))
                    incomplete += failed_stream
                    if code == 200 and not failed_stream:
                        success += 1
                        durations["successful_end_to_end_ms"].append(
                            stages["end_to_end_ms"]
                        )
                        durations["gateway_excluding_mock_handler_ms"].append(
                            stages["end_to_end_ms"] - stages.get("mock_transport_ms", 0)
                        )
                models.update(payload["model"] for _, payload in mock.calls)
                mock.calls.clear()
                memory.append(process.memory_info().rss)
                batches += 1
            elapsed = time.perf_counter() - started
            return {
                "seconds": elapsed,
                "batches": batches,
                "http_statuses": dict(status),
                "mock_model_selections": dict(models),
                "throughput_rps": sum(status.values()) / elapsed,
                "goodput_rps": success / elapsed,
                "rejection_rate": (sum(status.values()) - status[200])
                / sum(status.values()),
                "incomplete_streams_after_200": incomplete,
                "cpu_percent_one_core": (time.process_time() - cpu) / elapsed * 100,
                "rss_bytes_start_peak_end": [memory[0], max(memory), memory[-1]],
                "tamarillo_onnx_calls": int(sum(durations["tamarillo_onnx_ms_count"])),
                "horizon_onnx_calls": None
                if args.baseline_src
                else int(sum(durations["horizon_onnx_ms_count"])),
                "latency": {
                    key: {"n": len(samples), "percentiles": summary(samples)}
                    for key, samples in durations.items()
                },
            }

        async with app.router.lifespan_context(app):
            warmup = await batch(1, 0)
            if warmup[0][0] != 200:
                raise RuntimeError(f"Gateway warm-up failed for {arm}: {warmup[0][0]}")
            mock.calls.clear()
            results["arms"][arm] = measurements = {}
            for concurrency in (1, 4, 8, 16, 32):
                measurements[str(concurrency)] = await trial(concurrency, args.batches)
            if arm in ("P0_phase3", "P9_combined_experimental") and args.soak_seconds:
                measurements["soak_at_8"] = await trial(8, 1, args.soak_seconds)

    for arm in chosen:
        await evaluate_arm(arm)
        write_json(args.output, results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--baseline-src", type=Path)
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--batches", type=int, default=4)
    parser.add_argument("--soak-seconds", type=int, default=15)
    args = parser.parse_args()
    if args.batches < 1 or args.soak_seconds < 0:
        parser.error("invalid trial duration")
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
