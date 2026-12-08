"""Async adapter for an OpenAI-compatible chat provider."""

import json
import math
from collections.abc import AsyncGenerator
from urllib.parse import urlsplit

import httpx

from aegis.application.routing import ProviderUnavailable
from aegis.domain.contracts import (
    InferenceRequest,
    InferenceResponse,
    StreamEvent,
    Usage,
)


def _http_failure(exc: httpx.HTTPError) -> ProviderUnavailable:
    if isinstance(exc, httpx.HTTPStatusError):
        status = exc.response.status_code
        retryable = status in (408, 429) or 500 <= status <= 599
        retry_after = None
        if retryable:
            try:
                value = float(exc.response.headers.get("retry-after", ""))
                if math.isfinite(value) and value >= 0:
                    retry_after = min(value, 30.0)
            except ValueError:
                pass
        return ProviderUnavailable(
            "Provider request failed", retryable=retryable, retry_after=retry_after
        )
    return ProviderUnavailable(
        "Provider request failed", retryable=isinstance(exc, httpx.TransportError)
    )


class OpenAICompatibleProvider:
    def __init__(
        self,
        base_url: str,
        api_key: str,
        client: httpx.AsyncClient,
        stream_usage: bool = False,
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

    async def infer(self, request: InferenceRequest) -> InferenceResponse:
        if request.stream:
            raise ValueError("Streaming is not supported")
        try:
            response = await self._client.post(
                self._url,
                headers={"Authorization": f"Bearer {self._key}"},
                json={
                    "model": request.model,
                    "messages": [
                        {"role": m.role, "content": m.content} for m in request.messages
                    ],
                    "stream": False,
                },
                follow_redirects=False,
            )
            response.raise_for_status()
            data = response.json()
            choices = data["choices"]
            if (
                len(choices) != 1
                or not isinstance(choices[0]["message"]["content"], str)
                or choices[0]["message"].get("tool_calls")
                or choices[0].get("finish_reason") not in (None, "stop")
            ):
                raise ValueError("Unsupported provider response")
            usage = data.get("usage") or {}
            input_tokens = usage.get("prompt_tokens")
            output_tokens = usage.get("completion_tokens")
            if any(
                value is not None and (type(value) is not int or value < 0)
                for value in (input_tokens, output_tokens)
            ):
                raise ValueError("Invalid provider usage")
            return InferenceResponse(
                request.model,
                choices[0]["message"]["content"],
                Usage(input_tokens, output_tokens),
            )
        except httpx.HTTPError as exc:
            raise _http_failure(exc) from None
        except (
            KeyError,
            TypeError,
            ValueError,
            IndexError,
            AttributeError,
        ):
            raise ProviderUnavailable(
                "Provider request failed", retryable=False
            ) from None

    async def stream(self, request: InferenceRequest) -> AsyncGenerator[StreamEvent]:
        """Translate the supported text-only SSE subset into neutral events."""
        try:
            async with self._client.stream(
                "POST",
                self._url,
                headers={"Authorization": f"Bearer {self._key}"},
                json={
                    "model": request.model,
                    "messages": [
                        {"role": m.role, "content": m.content} for m in request.messages
                    ],
                    "stream": True,
                    **(
                        {"stream_options": {"include_usage": True}}
                        if self._stream_usage
                        else {}
                    ),
                },
                follow_redirects=False,
            ) as response:
                response.raise_for_status()
                data_lines: list[str] = []
                event_size = 0
                finished = False
                usage: Usage | None = None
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
                            if not finished:
                                raise ValueError("Missing provider finish reason")
                            yield StreamEvent("done", usage=usage)
                            return
                        payload = json.loads(data)
                        choices = payload["choices"]
                        if (
                            finished
                            and choices == []
                            and self._stream_usage
                            and usage is None
                        ):
                            reported = payload.get("usage")
                            if not isinstance(reported, dict):
                                raise ValueError("Invalid streaming usage")
                            input_tokens = reported.get("prompt_tokens")
                            output_tokens = reported.get("completion_tokens")
                            if any(
                                type(value) is not int or value < 0
                                for value in (input_tokens, output_tokens)
                            ):
                                raise ValueError("Invalid streaming usage")
                            usage = Usage(input_tokens, output_tokens)
                            continue
                        if finished:
                            raise ValueError("Unexpected event after completion")
                        if len(choices) != 1 or choices[0].get("index", 0) != 0:
                            raise ValueError("Unsupported stream choices")
                        if choices[0].get("finish_reason") not in (None, "stop"):
                            raise ValueError("Unsupported stream finish reason")
                        finished = choices[0].get("finish_reason") == "stop"
                        delta = choices[0]["delta"]
                        if set(delta) - {"role", "content"}:
                            raise ValueError("Unsupported stream delta")
                        if delta.get("role") not in (None, "assistant"):
                            raise ValueError("Unsupported stream role")
                        content = delta.get("content")
                        if content is not None:
                            if not isinstance(content, str):
                                raise ValueError("Unsupported stream content")
                            if content:
                                yield StreamEvent("content", content)
                raise ValueError("Incomplete provider stream")
        except httpx.HTTPError as exc:
            raise _http_failure(exc) from None
        except (
            KeyError,
            TypeError,
            ValueError,
            IndexError,
            AttributeError,
        ):
            raise ProviderUnavailable(
                "Provider stream failed", retryable=False
            ) from None
