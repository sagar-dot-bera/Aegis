import asyncio
import threading

import pytest

from aegis.adapters.bounded_executor import AnalysisOverloaded, BoundedExecutor
from aegis.adapters.detection import PatternDetector
from aegis.adapters.presidio_detection import PresidioDetector


def test_capacity_is_held_until_native_work_finishes() -> None:
    started = threading.Event()
    release = threading.Event()

    def work() -> None:
        started.set()
        release.wait(5)

    with BoundedExecutor(1, 0) as executor:
        future = executor.submit(work)
        assert started.wait(5)
        assert not future.cancel()
        with pytest.raises(AnalysisOverloaded):
            executor.submit(work)
        release.set()
        future.result(timeout=5)
        assert executor.submit(lambda: 42).result(timeout=5) == 42


def test_deterministic_detectors_use_bounded_executor() -> None:
    async def run() -> None:
        with BoundedExecutor(1, 1) as executor:
            pattern = PatternDetector(executor=executor)
            presidio = PresidioDetector(executor=executor)
            assert any(
                span.entity_type == "EMAIL"
                for span in await pattern.detect("alice@example.com")
            )
            assert any(
                span.entity_type == "EMAIL"
                for span in await presidio.detect("alice@example.com")
            )

    asyncio.run(run())
