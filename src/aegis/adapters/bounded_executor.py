"""Bound submitted native jobs even when their asyncio callers are cancelled."""

from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from threading import BoundedSemaphore
from typing import Any

from aegis.application.ports import AnalysisOverloaded


class BoundedExecutor(ThreadPoolExecutor):
    def __init__(self, workers: int, pending: int) -> None:
        super().__init__(max_workers=workers, thread_name_prefix="aegis-model")
        self._capacity = BoundedSemaphore(workers + pending)

    def submit(
        self, fn: Callable[..., Any], /, *args: Any, **kwargs: Any
    ) -> Future[Any]:
        if not self._capacity.acquire(blocking=False):
            raise AnalysisOverloaded("Local analysis capacity exhausted")
        try:
            future = super().submit(fn, *args, **kwargs)
        except BaseException:
            self._capacity.release()
            raise
        future.add_done_callback(lambda _: self._capacity.release())
        return future
