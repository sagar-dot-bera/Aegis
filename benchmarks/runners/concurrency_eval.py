"""CPU-only paired model measurements with randomized order and actual token counts."""

import argparse
import asyncio
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import psutil

from aegis.adapters.horizon import HorizonDetector
from aegis.adapters.tamarillo import TamarilloClassifier
from benchmarks.runners.common import SEED, metadata, summary, tokenizer, write_json

RUNS = {32: 100, 128: 25, 256: 16, 512: 10, 1024: 6, 2048: 6, 3072: 3}
PHRASE = " Update"


def make_input(encoder, target):
    prefix = "Summarize this public project note:"
    suffix = " Contact benchmark@example.invalid."
    overhead = len(encoder.encode(prefix + suffix).ids)
    text = prefix + PHRASE * (target - overhead) + suffix
    if len(encoder.encode(text).ids) != target:
        raise ValueError(
            "Benchmark token construction no longer yields intended length"
        )
    return text


async def benchmark(args):
    info = metadata()
    process = psutil.Process()
    encoder = tokenizer(args.classifier_dir)
    privacy_encoder = tokenizer(args.model_dir)
    rng = random.Random(SEED)
    workloads = []
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        privacy = HorizonDetector(
            args.model_dir, executor=executor, threads=args.threads
        )
        classifier = TamarilloClassifier(args.classifier_dir, executor, args.threads)
        await asyncio.gather(
            privacy.detect("Warm up."), classifier.classify("Warm up.")
        )
        idle = process.memory_info().rss
        for target, default_runs in RUNS.items():
            repetitions = args.runs or default_runs
            text = make_input(encoder, target)
            oversized = target > 2048
            peak = [process.memory_info().rss]

            async def classify(text=text, oversized=oversized):
                try:
                    await classifier.classify(text)
                except ValueError:
                    if not oversized:
                        raise
                else:
                    if oversized:
                        raise AssertionError("Expected oversized input to be rejected")

            async def sequential(text=text, classify=classify):
                await privacy.detect(text)
                await classify()

            async def concurrent(text=text, classify=classify):
                await asyncio.gather(privacy.detect(text), classify())

            async def sample_ram(peak=peak):
                while True:
                    peak.append(process.memory_info().rss)
                    await asyncio.sleep(0.025)

            modes = {
                "sequential": sequential,
                "concurrent": concurrent,
                "horizon": lambda text=text: privacy.detect(text),
                "tamarillo": classify,
            }
            if oversized:
                modes = {key: modes[key] for key in ("horizon", "tamarillo")}
            raw = {mode: [] for mode in modes}
            monitor = asyncio.create_task(sample_ram())
            try:
                for index in range(-args.warmup, repetitions):
                    order = list(modes)
                    rng.shuffle(order)
                    for mode in order:
                        start_cpu, start = time.process_time(), time.perf_counter()
                        await modes[mode]()
                        elapsed = time.perf_counter() - start
                        peak.append(process.memory_info().rss)
                        if index >= 0:
                            raw[mode].append(
                                {
                                    "iteration": index,
                                    "order": order.index(mode),
                                    "latency_ms": elapsed * 1000,
                                    "cpu_seconds": time.process_time() - start_cpu,
                                }
                            )
            finally:
                monitor.cancel()
                await asyncio.gather(monitor, return_exceptions=True)
            results = {}
            for mode, samples in raw.items():
                elapsed_ms = sum(row["latency_ms"] for row in samples)
                results[mode] = {
                    **summary([row["latency_ms"] for row in samples]),
                    "runs_per_second": len(samples) * 1000 / elapsed_ms,
                    "cpu_percent_one_core": 100_000
                    * sum(row["cpu_seconds"] for row in samples)
                    / elapsed_ms,
                    "raw": samples,
                }
            workloads.append(
                {
                    "tamarillo_tokens": target,
                    "horizon_tokens": len(privacy_encoder.encode(text).ids),
                    "oversized_classifier_rejected": oversized,
                    "repetitions": repetitions,
                    "idle_rss_bytes": idle,
                    "peak_sampled_rss_bytes": max(peak),
                    "p50_speedup": (
                        results["sequential"]["p50_ms"]
                        / results["concurrent"]["p50_ms"]
                    )
                    if not oversized
                    else None,
                    "modes": results,
                }
            )
            print(
                f"{args.workers} workers/{args.threads} threads: {target} tokens complete",
                flush=True,
            )
            # Keep completed workloads if a larger configuration is interrupted.
            write_json(
                args.output,
                {
                    "environment": info,
                    "workers": args.workers,
                    "threads": args.threads,
                    "warmup_per_mode": args.warmup,
                    "workloads": workloads,
                },
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--runs", type=int, help="Override repetition count at every length"
    )
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--model-dir", type=Path, default=Path("models/horizon"))
    parser.add_argument("--classifier-dir", type=Path, default=Path("models/tamarillo"))
    args = parser.parse_args()
    if (
        min(args.workers, args.threads) < 1
        or args.warmup < 0
        or (args.runs is not None and args.runs < 1)
    ):
        parser.error(
            "workers, threads and runs must be positive, warm-up cannot be negative"
        )
    asyncio.run(benchmark(args))


if __name__ == "__main__":
    main()
