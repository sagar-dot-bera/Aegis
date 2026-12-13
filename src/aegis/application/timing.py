"""Opt-in request timings for in-process profiling; no payloads or identifiers."""

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from threading import Lock
from time import perf_counter

request_timings: ContextVar[dict[str, float] | None] = ContextVar(
    "aegis_request_timings", default=None
)
_timing_lock = Lock()


def record(stage: str, start: float, *, count: bool = False) -> None:
    timings = request_timings.get()
    if timings is not None:
        elapsed = (perf_counter() - start) * 1000
        with _timing_lock:
            timings[stage] = timings.get(stage, 0.0) + elapsed
            if count:
                key = stage + "_count"
                timings[key] = timings.get(key, 0.0) + 1


@contextmanager
def measure(stage: str, *, count: bool = False) -> Iterator[None]:
    timings = request_timings.get()
    if timings is None:
        yield
        return
    start = perf_counter()
    try:
        yield
    finally:
        record(stage, start, count=count)
