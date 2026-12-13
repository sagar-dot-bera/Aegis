"""Bound wire bytes and decoded output before buffering or SSE parsing."""

import zlib
from collections.abc import AsyncIterator
from dataclasses import dataclass

import httpx

from aegis.application.routing import ProviderUnavailable
from aegis.application.telemetry import Telemetry


@dataclass(frozen=True, slots=True)
class ResponseLimits:
    buffered: int = 2_000_000
    streamed: int = 8_000_000
    telemetry: Telemetry | None = None

    def _reject(self) -> ProviderUnavailable:
        if self.telemetry is not None:
            self.telemetry.count("upstream_response_limit_rejections_total")
        return ProviderUnavailable(
            "Provider response exceeds its configured limit",
            retryable=False,
            code="upstream_response_too_large",
        )

    async def bytes(self, response: httpx.Response, limit: int) -> AsyncIterator[bytes]:
        declared = response.headers.get("content-length", "").lstrip("0")
        if (
            declared.isascii()
            and declared.isdecimal()
            and (len(declared) > len(str(limit)) or int(declared) > limit)
        ):
            raise self._reject()
        if response.is_stream_consumed:
            # In-memory transports may supply data already decoded by HTTPX.
            if len(response.content) > limit:
                raise self._reject()
            yield response.content
            return
        encoding = response.headers.get("content-encoding", "identity").lower().strip()
        if encoding not in {"identity", "gzip", "deflate", ""}:
            raise ValueError("Unsupported provider content encoding")
        decoder = (
            zlib.decompressobj(31 if encoding == "gzip" else zlib.MAX_WBITS)
            if encoding in {"gzip", "deflate"}
            else None
        )
        wire = decoded = 0
        try:
            async for chunk in response.aiter_raw():
                wire += len(chunk)
                if wire > limit:
                    raise self._reject()
                for offset in range(0, len(chunk), 16_384):
                    part = chunk[offset : offset + 16_384]
                    data = (
                        decoder.decompress(part, limit - decoded + 1)
                        if decoder is not None
                        else part
                    )
                    decoded += len(data)
                    if decoded > limit:
                        raise self._reject()
                    if decoder is not None and decoder.unused_data:
                        raise ValueError("Unexpected trailing compressed data")
                    if data:
                        yield data
            if decoder is not None and not decoder.eof:
                raise ValueError("Incomplete compressed response")
        except zlib.error:
            raise ValueError("Invalid compressed response") from None

    async def post(
        self,
        client: httpx.AsyncClient,
        url: str,
        headers: dict[str, str],
        payload: object,
    ) -> httpx.Response:
        async with client.stream(
            "POST",
            url,
            headers={**headers, "Accept-Encoding": "identity"},
            json=payload,
            follow_redirects=False,
        ) as response:
            data = bytearray()
            async for part in self.bytes(response, self.buffered):
                data.extend(part)
            # Retain only bounded bytes; response context owns connection cleanup.
            return httpx.Response(
                response.status_code,
                request=response.request,
                content=bytes(data),
                headers={
                    key: value
                    for key, value in response.headers.items()
                    if key not in {"content-length", "content-encoding"}
                },
            )


DEFAULT_RESPONSE_LIMITS = ResponseLimits()
