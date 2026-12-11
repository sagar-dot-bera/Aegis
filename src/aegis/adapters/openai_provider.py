"""Async adapter for an OpenAI-compatible chat provider."""

import json
import math
from collections.abc import AsyncGenerator
from typing import Any
from urllib.parse import urlsplit

import httpx

from aegis.application.routing import ProviderUnavailable
from aegis.domain.contracts import (
    InferenceRequest,
    InferenceResponse,
    StreamEvent,
    Usage,
)


def parse_usage(data: Any) -> Usage | None:
    """Normalize OpenAI-compatible counts; detail categories are subsets."""
    if data is None:
        return None
    if not isinstance(data, dict):
        raise TypeError("Invalid provider usage")
    details = [
        data.get(key) for key in ("completion_tokens_details", "prompt_tokens_details")
    ]
    if any(detail is not None and not isinstance(detail, dict) for detail in details):
        raise ValueError("Invalid provider usage details")
    values = (
        data.get("prompt_tokens"),
        data.get("completion_tokens"),
        (details[0] or {}).get("reasoning_tokens"),
        (details[1] or {}).get("cached_tokens"),
        data.get("total_tokens"),
    )
    if any(
        value is not None and (type(value) is not int or value < 0) for value in values
    ):
        raise ValueError("Invalid provider usage counts")
    return Usage(*values) if any(value is not None for value in values) else None


def _http_failure(exc: httpx.HTTPError, usage: Usage | None) -> ProviderUnavailable:
    if isinstance(exc, httpx.HTTPStatusError):
        status = exc.response.status_code
        retryable = status in (408, 429) or 500 <= status <= 599
        retry_after = None
        if retryable:
            try:
                value = float(exc.response.headers.get("retry-after", ""))
                if math.isfinite(value) and value >= 0:
                    retry_after = value
            except ValueError:
                pass
        if usage is None:
            try:
                usage = parse_usage(exc.response.json().get("usage"))
            except (TypeError, ValueError, AttributeError, httpx.ResponseNotRead):
                pass
        return ProviderUnavailable(
            "Provider request failed",
            retryable=retryable,
            retry_after=retry_after,
            usage=usage,
        )
    return ProviderUnavailable(
        "Provider request failed",
        retryable=isinstance(exc, httpx.TransportError),
        usage=usage,
    )


class OpenAICompatibleProvider:
    _allow_terminal_eof = False

    def __init__(
        self,
        base_url: str,
        api_key: str,
        client: httpx.AsyncClient,
        stream_usage: bool = False,
        output_token_parameter: str = "max_tokens",
    ) -> None:
        url = urlsplit(base_url)
        if (
            url.scheme != "https"
            or not url.hostname
            or url.username
            or url.password
            or url.query
            or url.fragment
        ):
            raise ValueError(
                "Provider URL must be an HTTPS URL without credentials or query"
            )
        if not api_key:
            raise ValueError("Provider key is required")
        self._url = base_url.rstrip("/") + "/chat/completions"
        self._key = api_key
        self._client = client
        self._stream_usage = stream_usage
        self._output_token_parameter = output_token_parameter

    def _normalize_usage(self, usage: Usage | None) -> Usage | None:
        return usage

    def _validate_stream_delta(
        self, delta: dict[str, Any], finish_reason: str | None
    ) -> None:
        if set(delta) - {"role", "content"}:
            raise ValueError("Unsupported stream delta")

    def _payload(self, request: InferenceRequest, *, stream: bool) -> dict[str, Any]:
        payload = {
            "model": request.model,
            "messages": [
                {"role": msg.role, "content": msg.content} for msg in request.messages
            ],
            "stream": stream,
        }
        if request.max_output_tokens is not None:
            payload[self._output_token_parameter] = request.max_output_tokens
        if request.temperature is not None:
            payload["temperature"] = request.temperature
        if stream and self._stream_usage:
            payload["stream_options"] = {"include_usage": True}
        return payload

    async def infer(self, request: InferenceRequest) -> InferenceResponse:
        if request.stream:
            raise ValueError("Streaming is not supported")
        usage = None
        try:
            response = await self._client.post(
                self._url,
                headers={"Authorization": f"Bearer {self._key}"},
                json=self._payload(request, stream=False),
                follow_redirects=False,
            )
            response.raise_for_status()
            data = response.json()
            usage = self._normalize_usage(parse_usage(data.get("usage")))
            choices = data["choices"]
            finish_reason = choices[0].get("finish_reason")
            if finish_reason is None:
                finish_reason = "stop"
            content = choices[0]["message"].get("content")
            if (
                len(choices) != 1
                or (
                    not isinstance(content, str)
                    and not (content is None and finish_reason == "length")
                )
                or choices[0]["message"].get("tool_calls")
                or finish_reason not in ("stop", "length")
            ):
                raise ValueError("Unsupported provider response")
            return InferenceResponse(
                request.model,
                content or "",
                usage,
                finish_reason,
            )
        except httpx.HTTPError as exc:
            failure = _http_failure(exc, usage)
            failure.usage = self._normalize_usage(failure.usage)
            raise failure from None
        except (
            KeyError,
            TypeError,
            ValueError,
            IndexError,
            AttributeError,
        ):
            raise ProviderUnavailable(
                "Provider request failed", retryable=False, usage=usage
            ) from None

    async def stream(self, request: InferenceRequest) -> AsyncGenerator[StreamEvent]:
        """Translate the supported text-only SSE subset into neutral events."""
        usage: Usage | None = None
        try:
            async with self._client.stream(
                "POST",
                self._url,
                headers={"Authorization": f"Bearer {self._key}"},
                json=self._payload(request, stream=True),
                follow_redirects=False,
            ) as response:
                if response.is_error:
                    error_body = bytearray()
                    async for part in response.aiter_bytes():
                        error_body.extend(part)
                        if len(error_body) > 65_536:
                            break
                    if len(error_body) <= 65_536:
                        try:
                            usage = parse_usage(json.loads(error_body).get("usage"))
                        except (TypeError, ValueError, AttributeError):
                            pass
                response.raise_for_status()
                data_lines: list[str] = []
                event_size = 0
                finish_reason = None
                async for line in response.aiter_lines():
                    if line.startswith(":"):
                        continue
                    if line.startswith("data:"):
                        data_lines.append(line[5:].removeprefix(" "))
                        event_size += len(data_lines[-1]) + 1
                        if event_size > 1_048_576:
                            raise ValueError("Provider event too large")
                    elif line == "" and data_lines:
                        data = "\n".join(data_lines)
                        data_lines.clear()
                        event_size = 0
                        if data == "[DONE]":
                            if finish_reason is None:
                                raise ValueError("Missing provider finish reason")
                            yield StreamEvent(
                                "done", usage=usage, finish_reason=finish_reason
                            )
                            return
                        payload = json.loads(data)
                        reported = self._normalize_usage(
                            parse_usage(payload.get("usage"))
                        )
                        choices = payload["choices"]
                        if (
                            finish_reason is not None
                            and choices == []
                            and self._stream_usage
                        ):
                            usage = reported or usage
                            continue
                        usage = reported or usage
                        if finish_reason is not None:
                            raise ValueError("Unexpected event after completion")
                        if len(choices) != 1 or choices[0].get("index", 0) != 0:
                            raise ValueError("Unsupported stream choices")
                        finish_reason = choices[0].get("finish_reason")
                        if finish_reason not in (None, "stop", "length"):
                            raise ValueError("Unsupported stream finish reason")
                        delta = choices[0]["delta"]
                        self._validate_stream_delta(delta, finish_reason)
                        if delta.get("role") not in (None, "assistant"):
                            raise ValueError("Unsupported stream role")
                        content = delta.get("content")
                        if content is not None:
                            if not isinstance(content, str):
                                raise ValueError("Unsupported stream content")
                            if content:
                                yield StreamEvent("content", content)
                if (
                    self._allow_terminal_eof
                    and finish_reason is not None
                    and not data_lines
                ):
                    yield StreamEvent("done", usage=usage, finish_reason=finish_reason)
                    return
                raise ValueError("Incomplete provider stream")
        except httpx.HTTPError as exc:
            failure = _http_failure(exc, usage)
            failure.usage = self._normalize_usage(failure.usage)
            raise failure from None
        except (
            KeyError,
            TypeError,
            ValueError,
            IndexError,
            AttributeError,
        ):
            raise ProviderUnavailable(
                "Provider stream failed", retryable=False, usage=usage
            ) from None
