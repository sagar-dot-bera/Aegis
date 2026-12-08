"""Measure local model latency; results do not include gateway or provider costs."""

import argparse
import asyncio
import json
import os
import platform
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from aegis.adapters.horizon import REVISION as HORIZON_REVISION
from aegis.adapters.horizon import HorizonDetector
from aegis.adapters.tamarillo import REVISION as TAMARILLO_REVISION
from aegis.adapters.tamarillo import TamarilloClassifier


def summary(samples: list[float]) -> dict[str, float]:
    values = sorted(samples)

    def percentile(p: float) -> float:
        index = (len(values) - 1) * p
        lower = int(index)
        upper = min(lower + 1, len(values) - 1)
        return values[lower] + (values[upper] - values[lower]) * (index - lower)

    return {
        "p50_ms": percentile(0.5),
        "p95_ms": percentile(0.95),
        "p99_ms": percentile(0.99),
        "mean_ms": statistics.mean(values),
    }


async def main(args: argparse.Namespace) -> None:
    text = (
        "Please summarize project status for Alice Smith at alice@example.com. "
        * args.prompt_repetitions
    )
    sequential: list[float] = []
    concurrent: list[float] = []
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        privacy = HorizonDetector(
            args.model_dir, executor=executor, threads=args.threads
        )
        classifier = TamarilloClassifier(
            args.classifier_dir, executor=executor, threads=args.threads
        )

        async def run(parallel: bool) -> float:
            start = time.perf_counter()
            if parallel:
                await asyncio.gather(privacy.detect(text), classifier.classify(text))
            else:
                await privacy.detect(text)
                await classifier.classify(text)
            return (time.perf_counter() - start) * 1000

        for _ in range(args.warmup):
            await run(True)
        for _ in range(args.runs):
            sequential.append(await run(False))
            concurrent.append(await run(True))
    print(
        json.dumps(
            {
                "platform": platform.platform(),
                "processor": platform.processor(),
                "logical_cpus": os.cpu_count(),
                "python": platform.python_version(),
                "horizon_revision": HORIZON_REVISION,
                "tamarillo_revision": TAMARILLO_REVISION,
                "workers": args.workers,
                "threads_per_model": args.threads,
                "warmup": args.warmup,
                "runs": args.runs,
                "prompt_characters": len(text),
                "sequential": summary(sequential),
                "concurrent": summary(concurrent),
                "scope": "local detector and classifier only; excludes gateway and provider",
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    if sys.argv[1:2] == ["--phase1"]:
        # Use the module entry point from the repository root.
        from benchmarks.runners.concurrency_eval import main as phase1

        del sys.argv[1]
        phase1()
        raise SystemExit(0)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--prompt-repetitions", type=int, default=1)
    parser.add_argument("--model-dir", type=Path, default=Path("models/horizon"))
    parser.add_argument("--classifier-dir", type=Path, default=Path("models/tamarillo"))
    args = parser.parse_args()
    if (
        min(args.runs, args.workers, args.threads, args.prompt_repetitions) < 1
        or args.warmup < 0
    ):
        parser.error(
            "runs, workers, threads and prompt repetitions must be positive; warmup cannot be negative"
        )
    asyncio.run(main(args))
