"""Bounded process-local metadata cache; content exists only during key derivation."""

import hmac
import math
import secrets
import time
from collections import OrderedDict
from dataclasses import dataclass
from threading import Lock

from aegis.application.telemetry import Telemetry
from aegis.application.timing import measure


@dataclass(frozen=True, slots=True)
class Entry[T]:
    size: int
    value: T


class AnalysisCache[T]:
    def __init__(
        self,
        revision: str,
        max_entries: int,
        max_bytes: int,
        ttl_seconds: float,
        *,
        telemetry: Telemetry | None = None,
        metric: str,
    ) -> None:
        if (
            not revision
            or not math.isfinite(ttl_seconds)
            or min(max_entries, max_bytes, ttl_seconds) <= 0
        ):
            raise ValueError("Invalid analysis cache settings")
        self._max_entries = max_entries
        self._max_bytes = max_bytes
        self._ttl = ttl_seconds
        self._telemetry = telemetry
        self._metric = metric
        self._secret = secrets.token_bytes(32)
        self._revision = hmac.digest(self._secret, revision.encode(), "sha256")
        self._entries: OrderedDict[bytes, Entry[T]] = OrderedDict()
        self._deadlines: OrderedDict[bytes, float] = OrderedDict()
        self._bytes = 0
        self._lock = Lock()

    def key(self, namespace: str, variant: str, text: str) -> bytes:
        mac = hmac.new(self._secret, digestmod="sha256")
        mac.update(self._revision)
        for part in (namespace, variant, text):
            encoded = part.encode("utf-8")
            mac.update(len(encoded).to_bytes(8, "big"))
            mac.update(encoded)
        return mac.digest()

    def _count(self, outcome: str) -> None:
        if self._telemetry is not None:
            self._telemetry.count(f"{self._metric}_{outcome}_total")

    def get(self, key: bytes) -> T | None:
        with measure("cache_lookup_ms"), self._lock:
            self._expire(time.monotonic())
            entry = self._entries.get(key)
            if entry is not None:
                self._entries.move_to_end(key)
                self._count("hits")
                return entry.value
            self._count("misses")
            return None

    def put(self, key: bytes, value: T, value_bytes: int) -> None:
        if value_bytes < 0:
            raise ValueError("Invalid cached value size")
        size = 256 + value_bytes  # Approximate per-key and both index records.
        if size > self._max_bytes:
            return
        with self._lock:
            now = time.monotonic()
            self._expire(now)
            existing = self._entries.pop(key, None)
            if existing is not None:
                self._bytes -= existing.size
                del self._deadlines[key]
            while (
                len(self._entries) >= self._max_entries
                or self._bytes + size > self._max_bytes
            ):
                evicted, removed = self._entries.popitem(last=False)
                del self._deadlines[evicted]
                self._bytes -= removed.size
                self._count("evictions")
            self._entries[key] = Entry(size, value)
            self._deadlines[key] = now + self._ttl
            self._bytes += size

    def _expire(self, now: float) -> None:
        while self._deadlines:
            oldest = next(iter(self._deadlines))
            if self._deadlines[oldest] > now:
                break
            del self._deadlines[oldest]
            self._bytes -= self._entries.pop(oldest).size
            self._count("expirations")

    def expire(self) -> None:
        with self._lock:
            self._expire(time.monotonic())

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self._deadlines.clear()
            self._bytes = 0
