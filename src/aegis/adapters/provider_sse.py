"""Bounded SSE framing independent of HTTP transport partitions."""

import re
from collections.abc import AsyncIterator

import httpx

from aegis.adapters.response_limits import DEFAULT_RESPONSE_LIMITS, ResponseLimits

_NEWLINE = re.compile(rb"[\r\n]")


async def read_events(
    response: httpx.Response, limits: ResponseLimits = DEFAULT_RESPONSE_LIMITS
) -> AsyncIterator[tuple[str, str]]:
    line = bytearray()
    data: list[str] = []
    name = "message"
    size = 0
    after_cr = False
    limit = 1_048_576
    async for chunk in limits.bytes(response, limits.streamed):
        start = 0
        for match in _NEWLINE.finditer(chunk):
            end = match.start()
            if after_cr and start == end and match.group() == b"\n":
                start = end + 1
                after_cr = False
                continue
            after_cr = match.group() == b"\r"
            size += end - start + 1
            if size > limit:
                raise ValueError("Provider event too large")
            line.extend(chunk[start:end])
            start = end + 1
            if not line:
                if data:
                    yield name, "\n".join(data)
                data.clear()
                name = "message"
                size = 0
                continue
            if line.startswith(b"data:"):
                data.append(line[5:].decode().removeprefix(" "))
            elif line.startswith(b"event:"):
                name = line[6:].decode().removeprefix(" ")
            line.clear()
        if start < len(chunk):
            after_cr = False
            if size + len(chunk) - start > limit:
                raise ValueError("Provider event too large")
            size += len(chunk) - start
            line.extend(chunk[start:])
    if line or data:
        raise ValueError("Incomplete provider event")
