"""Ephemeral, request-scoped placeholder storage."""

import asyncio
import secrets
import time
from collections.abc import Callable

from aegis.domain.contracts import RequestContext


class MemoryVault:
    def __init__(
        self, ttl_seconds: float = 300, clock: Callable[[], float] = time.monotonic
    ) -> None:
        if ttl_seconds <= 0:
            raise ValueError("TTL must be positive")
        self._ttl = ttl_seconds
        self._clock = clock
        self._values: dict[str, tuple[RequestContext, str, float]] = {}

    def cleanup(self) -> None:
        now = self._clock()
        self._values = {
            key: value for key, value in self._values.items() if value[2] > now
        }

    async def store(self, context: RequestContext, value: str) -> str:
        self.cleanup()
        for token, (owner, existing, _) in self._values.items():
            if owner == context and existing == value:
                return token
        token = f"<AEGIS_{secrets.token_hex(24)}>"
        self._values[token] = (context, value, self._clock() + self._ttl)
        return token

    async def restore(self, context: RequestContext, placeholder: str) -> str | None:
        self.cleanup()
        item = self._values.get(placeholder)
        if item is None or item[0] != context:
            return None
        return item[1]

    async def clear(self, context: RequestContext) -> None:
        self._values = {
            key: item for key, item in self._values.items() if item[0] != context
        }

    async def run_cleanup(self, interval_seconds: float = 30) -> None:
        """Run as a lifespan task; cancellation stops cleanup promptly."""
        if interval_seconds <= 0:
            raise ValueError("Cleanup interval must be positive")
        while True:
            await asyncio.sleep(interval_seconds)
            self.cleanup()
