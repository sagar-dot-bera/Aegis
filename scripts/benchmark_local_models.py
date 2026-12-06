"""Compare warm local model inference latency on a synthetic prompt."""

import asyncio
import platform
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from aegis.adapters.horizon import HorizonDetector
from aegis.adapters.tamarillo import TamarilloClassifier


async def main() -> None:
    text = "Please summarize the project status for Alice Smith at alice@example.com."
    with ThreadPoolExecutor(max_workers=2) as executor:
        privacy = HorizonDetector(Path("models/horizon"), executor=executor, threads=1)
        classifier = TamarilloClassifier(
            Path("models/tamarillo"), executor=executor, threads=1
        )
        await asyncio.gather(privacy.detect(text), classifier.classify(text))
        sequential = []
        concurrent = []
        for _ in range(5):
            start = time.perf_counter()
            await privacy.detect(text)
            await classifier.classify(text)
            sequential.append(time.perf_counter() - start)
            start = time.perf_counter()
            await asyncio.gather(privacy.detect(text), classifier.classify(text))
            concurrent.append(time.perf_counter() - start)
        print(
            f"{platform.platform()} sequential median={statistics.median(sequential) * 1000:.1f}ms concurrent median={statistics.median(concurrent) * 1000:.1f}ms (5 warm runs, 1 ORT thread/model)"
        )


if __name__ == "__main__":
    asyncio.run(main())
