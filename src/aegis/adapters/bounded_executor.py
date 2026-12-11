"""Bound submitted native jobs even when their asyncio callers are cancelled."""

from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from contextvars import copy_context
from threading import BoundedSemaphore
from time import perf_counter
from typing import Any

from aegis.application.ports import AnalysisOverloaded
from aegis.application.timing import record, request_timings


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
            if request_timings.get() is None:
                future = super().submit(fn, *args, **kwargs)
            else:
                context = copy_context()
                submitted = perf_counter()

                def run() -> Any:
                    record("native_queue_wait_ms", submitted)
                    return fn(*args, **kwargs)

                future = super().submit(context.run, run)
        except BaseException:
            self._capacity.release()
            raise
        future.add_done_callback(lambda _: self._capacity.release())
        return future
