"""Async adapter for an OpenAI-compatible chat provider."""

import json
import math
from collections.abc import AsyncGenerator
from typing import Any
from urllib.parse import urlsplit

import httpx

from aegis.adapters.provider_sse import read_events
from aegis.adapters.response_limits import DEFAULT_RESPONSE_LIMITS, ResponseLimits
from aegis.application.routing import ProviderUnavailable
from aegis.application.timing import measure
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
            code="upstream_rate_limited" if status == 429 else "provider_unavailable",
        )
    return ProviderUnavailable(
        "Provider request failed",
        retryable=isinstance(exc, httpx.TransportError),
        usage=usage,
        code="timeout"
        if isinstance(exc, httpx.TimeoutException)
        else "provider_unavailable",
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
        reasoning_effort: bool = False,
        limits: ResponseLimits = DEFAULT_RESPONSE_LIMITS,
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
        self._reasoning_effort = reasoning_effort
        self._limits = limits

    def accepts(self, request: InferenceRequest) -> bool:
        extensions = request.extensions
        return (
            extensions.gemini_thinking_budget is None
            and extensions.anthropic_cache is None
            and (extensions.openai_reasoning_effort is None or self._reasoning_effort)
            and (not request.include_stream_usage or self._stream_usage)
        )

    def _normalize_usage(self, usage: Usage | None) -> Usage | None:
        return usage

    def _validate_stream_delta(
        self, delta: dict[str, Any], finish_reason: str | None
    ) -> None:
        if set(delta) - {"role", "content"}:
            raise ValueError("Unsupported stream delta")

    def _payload(self, request: InferenceRequest, *, stream: bool) -> dict[str, Any]:
        if not self.accepts(request):
            raise ValueError("Request cannot be serialized by this adapter")
        payload = {
            "model": request.model,
            "messages": [
                {
                    "role": msg.role,
                    "content": msg.content
                    if len(msg.blocks) == 1
                    else [
                        {"type": "text", "text": block.text}
                        for block in msg.blocks
                        if block.text
                    ],
                }
                for msg in request.messages
            ],
            "stream": stream,
        }
        if request.max_output_tokens is not None:
            payload[self._output_token_parameter] = request.max_output_tokens
        if request.temperature is not None:
            payload["temperature"] = request.temperature
        if request.top_p is not None:
            payload["top_p"] = request.top_p
        if request.stop_sequences:
            payload["stop"] = request.stop_sequences
        if request.extensions.openai_reasoning_effort is not None:
            payload["reasoning_effort"] = request.extensions.openai_reasoning_effort
        if stream and self._stream_usage:
            payload["stream_options"] = {"include_usage": True}
        return payload

    async def infer(self, request: InferenceRequest) -> InferenceResponse:
        if request.stream:
            raise ValueError("Streaming is not supported")
        usage = None
        try:
            with measure("outbound_serialization_ms"):
                payload = self._payload(request, stream=False)
            response = await self._limits.post(
                self._client,
                self._url,
                {"Authorization": f"Bearer {self._key}"},
                payload,
            )
            response.raise_for_status()
            with measure("response_normalization_ms"):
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
                    and not (
                        content is None
                        and finish_reason in ("length", "content_filter")
                    )
                )
                or choices[0]["message"].get("tool_calls")
                or finish_reason not in ("stop", "length", "content_filter")
            ):
                raise ValueError("Unsupported provider response")
            return InferenceResponse(
                request.model,
                content or "",
                usage,
                finish_reason,
                data.get("id") if isinstance(data.get("id"), str) else None,
                data.get("model") if isinstance(data.get("model"), str) else None,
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
                "Provider request failed",
                retryable=False,
                usage=usage,
                code="invalid_provider_response",
            ) from None

    async def stream(self, request: InferenceRequest) -> AsyncGenerator[StreamEvent]:
        """Translate the supported text-only SSE subset into neutral events."""
        usage: Usage | None = None
        try:
            with measure("outbound_serialization_ms"):
                payload = self._payload(request, stream=True)
            async with self._client.stream(
                "POST",
                self._url,
                headers={
                    "Authorization": f"Bearer {self._key}",
                    "Accept-Encoding": "identity",
                },
                json=payload,
                follow_redirects=False,
            ) as response:
                if response.is_error:
                    error_body = bytearray()
                    async for part in self._limits.bytes(
                        response, min(self._limits.buffered, 65_536)
                    ):
                        error_body.extend(part)
                    try:
                        usage = parse_usage(json.loads(error_body).get("usage"))
                    except (TypeError, ValueError, AttributeError):
                        pass
                response.raise_for_status()
                finish_reason = None
                async for _name, data in read_events(response, self._limits):
                    if data == "[DONE]":
                        if finish_reason is None:
                            raise ValueError("Missing provider finish reason")
                        yield StreamEvent(
                            "done", usage=usage, finish_reason=finish_reason
                        )
                        return
                    with measure("provider_stream_event_ms", count=True):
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
                        if finish_reason not in (
                            None,
                            "stop",
                            "length",
                            "content_filter",
                        ):
                            raise ValueError("Unsupported stream finish reason")
                        delta = choices[0]["delta"]
                        self._validate_stream_delta(delta, finish_reason)
                        if delta.get("role") not in (None, "assistant"):
                            raise ValueError("Unsupported stream role")
                        content = delta.get("content")
                        if content is not None and not isinstance(content, str):
                            raise ValueError("Unsupported stream content")
                    if content:
                        yield StreamEvent("content", content)
                if self._allow_terminal_eof and finish_reason is not None:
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
                "Provider stream failed",
                retryable=False,
                usage=usage,
                code="invalid_provider_response",
            ) from None
