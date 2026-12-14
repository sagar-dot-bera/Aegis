"""HTTP-only Anthropic Messages and Gemini GenerateContent outbound adapters."""

import json
import re
from collections.abc import AsyncGenerator, AsyncIterator
from dataclasses import replace
from typing import Any, Literal
from urllib.parse import urlsplit

import httpx

from aegis.adapters.openai_provider import _http_failure
from aegis.adapters.provider_sse import read_events
from aegis.adapters.response_limits import DEFAULT_RESPONSE_LIMITS, ResponseLimits
from aegis.application.routing import ProviderUnavailable
from aegis.application.timing import measure
from aegis.domain.contracts import (
    Capability,
    ContentBlock,
    FinishReason,
    InferenceRequest,
    InferenceResponse,
    Message,
    StreamEvent,
    Usage,
)

_ANTHROPIC_FINISH = {
    "end_turn": FinishReason.STOP,
    "max_tokens": FinishReason.LENGTH,
    "stop_sequence": FinishReason.STOP_SEQUENCE,
    "refusal": FinishReason.SAFETY,
}
_GEMINI_FINISH = {
    "STOP": FinishReason.STOP,
    "MAX_TOKENS": FinishReason.LENGTH,
    "SAFETY": FinishReason.SAFETY,
    "RECITATION": FinishReason.SAFETY,
    "BLOCKLIST": FinishReason.SAFETY,
    "PROHIBITED_CONTENT": FinishReason.SAFETY,
    "SPII": FinishReason.SAFETY,
}


def _count(value: Any) -> int | None:
    if value is None:
        return None
    if type(value) is not int or value < 0:
        raise ValueError("Invalid token count")
    return value


def _merge_usage(previous: Usage, newer: Usage) -> Usage:
    fields = (
        "input_tokens",
        "output_tokens",
        "reasoning_tokens",
        "cached_input_tokens",
        "total_tokens",
        "cache_creation_input_tokens",
    )
    result = {}
    for name in fields:
        old, new = getattr(previous, name), getattr(newer, name)
        if old is not None and new is not None and new < old:
            raise ValueError("Provider usage decreased")
        result[name] = old if new is None else new
    return replace(previous, **result)


def _anthropic_usage(data: Any, previous: Usage | None = None) -> Usage:
    if not isinstance(data, dict):
        raise TypeError("Invalid provider usage")
    counts = [
        _count(data.get(key))
        for key in (
            "input_tokens",
            "cache_creation_input_tokens",
            "cache_read_input_tokens",
            "output_tokens",
        )
    ]
    uncached, created, cached, output = counts
    if previous is not None:
        if uncached is None and previous.input_tokens is not None:
            uncached = (
                previous.input_tokens
                - (previous.cache_creation_input_tokens or 0)
                - (previous.cached_input_tokens or 0)
            )
        created = previous.cache_creation_input_tokens if created is None else created
        cached = previous.cached_input_tokens if cached is None else cached
        output = previous.output_tokens if output is None else output
    input_count = (
        None if uncached is None else uncached + (created or 0) + (cached or 0)
    )
    return Usage(
        input_count,
        output,
        cached_input_tokens=cached,
        total_tokens=input_count + output
        if input_count is not None and output is not None
        else None,
        cache_creation_input_tokens=created,
    )


def _gemini_usage(data: Any) -> Usage:
    if not isinstance(data, dict):
        raise TypeError("Invalid provider usage")
    counts = [
        _count(data.get(key))
        for key in (
            "promptTokenCount",
            "candidatesTokenCount",
            "thoughtsTokenCount",
            "cachedContentTokenCount",
            "totalTokenCount",
        )
    ]
    input_count, candidates, thoughts, cached, total = counts
    output = candidates + (thoughts or 0) if candidates is not None else None
    return Usage(input_count, output, thoughts, cached, total)


def _conversation(
    request: InferenceRequest,
) -> tuple[tuple[Message, ...], tuple[Message, ...]]:
    systems = tuple(message for message in request.messages if message.role == "system")
    conversation = request.messages[len(systems) :]
    if (
        len(systems) > 1
        or not conversation
        or any(message.role == "system" for message in conversation)
    ):
        raise ValueError(
            "Native inference requires at most one leading system message and a conversation"
        )
    return systems, conversation


def _stop_sequence(
    value: Any, finish: FinishReason, configured: tuple[str, ...]
) -> str | None:
    if finish != FinishReason.STOP_SEQUENCE:
        if value is not None:
            raise ValueError("Unexpected provider stop sequence")
        return None
    if not isinstance(value, str) or value not in configured:
        raise ValueError("Invalid provider stop sequence")
    return value


class NativeProvider:
    def __init__(
        self,
        protocol: Literal["anthropic", "gemini"],
        api_key: str,
        client: httpx.AsyncClient,
        base_url: str | None = None,
        limits: ResponseLimits = DEFAULT_RESPONSE_LIMITS,
    ) -> None:
        self._protocol = protocol
        default = (
            "https://api.anthropic.com/v1"
            if protocol == "anthropic"
            else "https://generativelanguage.googleapis.com/v1beta"
        )
        self._base = (base_url or default).rstrip("/")
        url = urlsplit(self._base)
        if (
            url.scheme != "https"
            or not url.hostname
            or url.username
            or url.password
            or url.query
            or url.fragment
            or not api_key
        ):
            raise ValueError(
                "Native provider requires an HTTPS endpoint and a configured key"
            )
        self._headers = (
            {"x-api-key": api_key, "anthropic-version": "2023-06-01"}
            if protocol == "anthropic"
            else {"x-goog-api-key": api_key}
        )
        self._client = client
        self._limits = limits

    def accepts(self, request: InferenceRequest) -> bool:
        native_extension = (
            Capability.ANTHROPIC_CACHE
            if self._protocol == "anthropic"
            else Capability.GEMINI_THINKING
        )
        extensions = {
            Capability.ANTHROPIC_CACHE,
            Capability.GEMINI_THINKING,
            Capability.OPENAI_REASONING,
        }
        if request.required_capabilities & (extensions - {native_extension}):
            return False
        try:
            _conversation(request)
        except ValueError:
            return False
        return self._protocol != "anthropic" or (
            (request.temperature is None or request.temperature <= 1)
            and request.max_output_tokens is not None
        )

    def _url(self, request: InferenceRequest) -> str:
        if self._protocol == "anthropic":
            return self._base + "/messages"
        model = request.model.removeprefix("models/")
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", model):
            raise ValueError("Invalid Gemini provider model")
        operation = (
            "streamGenerateContent?alt=sse" if request.stream else "generateContent"
        )
        return f"{self._base}/models/{model}:{operation}"

    def _payload(self, request: InferenceRequest) -> dict[str, Any]:
        if not self.accepts(request):
            raise ValueError("Request cannot be serialized by this adapter")
        system, conversation = _conversation(request)
        if self._protocol == "anthropic":

            def blocks(texts: tuple[Message, ...]) -> list[dict[str, str]]:
                return [
                    {"type": "text", "text": block.text}
                    for message in texts
                    for block in message.blocks
                    if block.text
                ]

            payload: dict[str, Any] = {
                "model": request.model,
                "stream": request.stream,
                "max_tokens": request.max_output_tokens,
                "messages": [
                    {"role": message.role, "content": blocks((message,))}
                    for message in conversation
                ],
            }
            if system:
                payload["system"] = blocks(system)
            if request.extensions.anthropic_cache is not None:
                payload["cache_control"] = {"type": request.extensions.anthropic_cache}
            config = payload
            names = "temperature", "top_p", "stop_sequences"
        else:

            def parts(texts: tuple[Message, ...]) -> list[dict[str, str]]:
                return [
                    {"text": block.text}
                    for message in texts
                    for block in message.blocks
                    if block.text
                ]

            payload = {
                "contents": [
                    {
                        "role": "model" if message.role == "assistant" else "user",
                        "parts": parts((message,)),
                    }
                    for message in conversation
                ]
            }
            if system:
                payload["systemInstruction"] = {"parts": parts(system)}
            config = {}
            payload["generationConfig"] = config
            names = "temperature", "topP", "stopSequences"
            if request.max_output_tokens is not None:
                config["maxOutputTokens"] = request.max_output_tokens
            if request.response_format == "text":
                config["responseMimeType"] = "text/plain"
            if request.extensions.gemini_thinking_budget is not None:
                config["thinkingConfig"] = {
                    "thinkingBudget": request.extensions.gemini_thinking_budget,
                    "includeThoughts": False,
                }
        for name, value in zip(
            names,
            (request.temperature, request.top_p, request.stop_sequences or None),
            strict=True,
        ):
            if value is not None:
                config[name] = value
        return payload

    async def infer(self, request: InferenceRequest) -> InferenceResponse:
        usage: Usage | None = None
        try:
            with measure("outbound_serialization_ms"):
                url, payload = self._url(request), self._payload(request)
            response = await self._limits.post(
                self._client, url, self._headers, payload
            )
            response.raise_for_status()
            with measure("response_normalization_ms"):
                data = response.json()
                stop = None
                if self._protocol == "anthropic":
                    usage = _anthropic_usage(data.get("usage", {}))
                    finish = _ANTHROPIC_FINISH[data["stop_reason"]]
                    stop = _stop_sequence(
                        data.get("stop_sequence"), finish, request.stop_sequences
                    )
                    texts = tuple(_anthropic_text(block) for block in data["content"])
                    model = data.get("model")
                    identity = data.get("id")
                else:
                    usage = _gemini_usage(data.get("usageMetadata", {}))
                    texts, gemini_finish = _gemini_candidate(data)
                    if gemini_finish is None:
                        raise ValueError("Missing provider finish")
                    finish = gemini_finish
                    model = data.get("modelVersion")
                    identity = data.get("responseId")
                return InferenceResponse(
                    request.model,
                    "".join(texts),
                    usage if usage != Usage() else None,
                    finish,
                    identity if isinstance(identity, str) else None,
                    model if isinstance(model, str) else None,
                    tuple(ContentBlock(text) for text in texts),
                    stop,
                )
        except httpx.HTTPError as exc:
            raise _http_failure(exc, usage) from None
        except (ValueError, TypeError, KeyError, IndexError, AttributeError):
            raise ProviderUnavailable(
                "Invalid provider response",
                retryable=False,
                usage=usage,
                code="invalid_provider_response",
            ) from None

    async def stream(self, request: InferenceRequest) -> AsyncGenerator[StreamEvent]:
        state = _NativeStream(self._protocol, request.stop_sequences)
        try:
            with measure("outbound_serialization_ms"):
                url, payload = self._url(request), self._payload(request)
            async with self._client.stream(
                "POST",
                url,
                headers={**self._headers, "Accept-Encoding": "identity"},
                json=payload,
                follow_redirects=False,
            ) as response:
                response.raise_for_status()
                async for event in state.events(response, self._limits):
                    yield event
        except httpx.HTTPError as exc:
            raise _http_failure(exc, state.usage) from None
        except (ValueError, TypeError, KeyError, IndexError, AttributeError):
            raise ProviderUnavailable(
                "Invalid provider stream",
                retryable=False,
                usage=state.usage,
                code="invalid_provider_response",
            ) from None


def _anthropic_text(block: Any) -> str:
    if block.get("type") != "text" or not isinstance(block.get("text"), str):
        raise ValueError("Unsupported provider content")
    return str(block["text"])


def _gemini_candidate(
    data: dict[str, Any],
) -> tuple[tuple[str, ...], FinishReason | None]:
    candidates = data.get("candidates", [])
    if not candidates:
        feedback = data.get("promptFeedback", {})
        if feedback.get("blockReason") in {
            "SAFETY",
            "BLOCKLIST",
            "PROHIBITED_CONTENT",
            "OTHER",
        }:
            return (), FinishReason.SAFETY
        raise ValueError("Missing provider candidate")
    if len(candidates) != 1 or candidates[0].get("index", 0) != 0:
        raise ValueError("Unsupported provider candidates")
    candidate = candidates[0]
    reason = candidate.get("finishReason")
    texts = []
    for part in candidate.get("content", {}).get("parts", []):
        if (
            set(part) - {"text", "thought", "thoughtSignature"}
            or part.get("thought", False) is not False
            or (
                "thoughtSignature" in part
                and not isinstance(part["thoughtSignature"], str)
            )
            or not isinstance(part.get("text"), str)
        ):
            raise ValueError("Unsupported provider content")
        # Signatures are opaque Gemini metadata, not part of visible AIR text.
        texts.append(part["text"])
    return tuple(texts), _GEMINI_FINISH[reason] if reason else None


class _NativeStream:
    def __init__(
        self, protocol: Literal["anthropic", "gemini"], stop_sequences: tuple[str, ...]
    ) -> None:
        self.protocol = protocol
        self.stop_sequences = stop_sequences
        self.stop_sequence: str | None = None
        self.message_id: str | None = None
        self.usage: Usage | None = None
        self.finish: FinishReason | None = None
        self.started = False
        self.open = False
        self.index = 0

    async def events(
        self, response: httpx.Response, limits: ResponseLimits
    ) -> AsyncIterator[StreamEvent]:
        async for name, raw in read_events(response, limits):
            with measure("provider_stream_event_ms", count=True):
                data = json.loads(raw)
                if self.protocol == "anthropic":
                    events = self.anthropic(name, data)
                else:
                    events = self.gemini(data)
            for event in events:
                yield event
                if event.kind == "done":
                    return
        if self.protocol != "gemini" or self.finish is None:
            raise ValueError("Incomplete provider stream")
        if self.open:
            yield StreamEvent("content_block_end", block_index=self.index)
        yield StreamEvent(
            "done",
            usage=self.usage,
            finish_reason=self.finish,
            message_id=self.message_id,
        )

    def gemini(self, data: dict[str, Any]) -> tuple[StreamEvent, ...]:
        if "usageMetadata" in data:
            self.usage = _merge_usage(
                self.usage or Usage(), _gemini_usage(data["usageMetadata"])
            )
        if self.finish is not None:
            if set(data) <= {"usageMetadata", "responseId", "modelVersion"}:
                return ()
            raise ValueError("Unexpected provider frame after completion")
        if (
            data.get("candidates") == []
            and "usageMetadata" in data
            and not data.get("promptFeedback")
        ):
            return ()
        texts, self.finish = _gemini_candidate(data)
        identity = data.get("responseId")
        if self.message_id is None and isinstance(identity, str):
            self.message_id = identity
        events = []
        for offset, text in enumerate(texts):
            if offset:
                events.append(StreamEvent("content_block_end", block_index=self.index))
                self.index += 1
                self.open = False
            if not self.open:
                events.append(
                    StreamEvent("content_block_start", block_index=self.index)
                )
                self.open = True
            if text:
                events.append(StreamEvent("content", text, block_index=self.index))
        return tuple(events)

    def anthropic(self, name: str, data: dict[str, Any]) -> tuple[StreamEvent, ...]:
        if name != data.get("type"):
            raise ValueError("Invalid provider event name")
        if name == "ping":
            return ()
        if name == "message_start" and not self.started:
            message = data["message"]
            if message.get("role") != "assistant" or message.get("content") != []:
                raise ValueError("Invalid provider message start")
            self.usage = _anthropic_usage(message.get("usage", {}))
            if isinstance(message.get("id"), str):
                self.message_id = message["id"]
            self.started = True
            return ()
        if not self.started:
            raise ValueError("Missing provider message start")
        if name == "message_stop" and self.finish is not None:
            return (
                StreamEvent(
                    "done",
                    usage=self.usage,
                    finish_reason=self.finish,
                    message_id=self.message_id,
                    stop_sequence=self.stop_sequence,
                ),
            )
        if self.finish is not None:
            raise ValueError("Unexpected provider event after completion")
        if name == "message_delta" and not self.open:
            self.finish = _ANTHROPIC_FINISH[data["delta"]["stop_reason"]]
            self.stop_sequence = _stop_sequence(
                data["delta"].get("stop_sequence"), self.finish, self.stop_sequences
            )
            self.usage = _merge_usage(
                self.usage or Usage(),
                _anthropic_usage(data.get("usage", {}), self.usage),
            )
            return ()
        if type(data.get("index")) is not int or data["index"] != self.index:
            raise ValueError("Invalid provider block index")
        if name == "content_block_start" and not self.open:
            text = _anthropic_text(data["content_block"])
            self.open = True
            events = (
                StreamEvent(
                    "content_block_start", usage=self.usage, block_index=self.index
                ),
            )
            return (
                (*events, StreamEvent("content", text, block_index=self.index))
                if text
                else events
            )
        if name == "content_block_delta" and self.open:
            delta = data["delta"]
            if delta.get("type") != "text_delta" or not isinstance(
                delta.get("text"), str
            ):
                raise ValueError("Unsupported provider delta")
            return (StreamEvent("content", delta["text"], block_index=self.index),)
        if name == "content_block_stop" and self.open:
            self.open = False
            index = self.index
            self.index += 1
            return (StreamEvent("content_block_end", block_index=index),)
        raise ValueError("Unexpected provider event")
