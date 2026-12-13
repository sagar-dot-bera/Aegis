"""Native HTTP protocol normalization and response serialization around AIR."""

import json
import time
from dataclasses import dataclass
from typing import Any, Literal

from aegis.adapters.translation import MappingEngine, load_mappings
from aegis.application.timing import measure
from aegis.domain.contracts import (
    ContentBlock,
    FinishReason,
    InferenceError,
    InferenceRequest,
    InferenceResponse,
    Message,
    ProviderExtensions,
    StreamEvent,
    Usage,
)

ProtocolName = Literal["canonical", "openai", "anthropic", "gemini"]


class UnsupportedFeature(ValueError):
    """A field or content type outside the gateway's implemented subset."""


def _object(value: Any, allowed: set[str]) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise TypeError("Expected an object")
    if set(value) - allowed:
        raise UnsupportedFeature("Unsupported request field")
    return value


def _text(value: Any) -> ContentBlock:
    if not isinstance(value, str) or not value:
        raise ValueError("Expected nonempty text")
    value.encode("utf-8")
    return ContentBlock(value)


def _blocks(value: Any, protocol: ProtocolName) -> tuple[ContentBlock, ...]:
    if isinstance(value, str) and protocol != "gemini":
        return (_text(value),)
    if not isinstance(value, list) or not 1 <= len(value) <= 128:
        raise ValueError("Expected one or more content blocks")
    blocks = []
    for item in value:
        part = _object(item, {"text"} if protocol == "gemini" else {"type", "text"})
        if protocol != "gemini" and part.get("type") != "text":
            raise UnsupportedFeature("Unsupported content block")
        blocks.append(_text(part.get("text")))
    return tuple(blocks)


@dataclass(frozen=True, slots=True)
class Normalized:
    request: InferenceRequest
    sensitivity: str = "normal"


class InboundRegistry:
    def __init__(self) -> None:
        self._mappings = load_mappings()

    def normalize(
        self,
        protocol: ProtocolName,
        payload: Any,
        model: str = "",
        stream: bool = False,
    ) -> Normalized:
        with measure("inbound_normalization_ms"):
            if protocol == "gemini":
                return self._gemini(payload, model, stream)
            if protocol == "anthropic":
                return self._anthropic(payload)
            return self._chat(payload, protocol)

    @staticmethod
    def _air(
        model: Any,
        messages: list[Message],
        stream: Any,
        config: dict[str, Any],
        extensions: ProviderExtensions,
        *,
        include_usage: bool | None = None,
        response_format: Literal["text"] | None = None,
    ) -> InferenceRequest:
        explicit_nulls = frozenset(
            key for key, value in config.items() if value is None
        )
        stops = config.pop("stop_sequences", ())
        if stops is None:
            stops = ()
        if not isinstance(stops, (tuple, list)):
            raise TypeError("Expected an array of stop sequences")
        for stop in stops:
            _text(stop)
        with measure("air_validation_ms"):
            return InferenceRequest(
                model,
                tuple(messages),
                stream,
                **config,
                stop_sequences=tuple(stops),
                extensions=extensions,
                explicit_nulls=explicit_nulls,
                response_format=response_format,
                include_stream_usage=include_usage,
            )

    @staticmethod
    def _messages(
        value: Any, protocol: ProtocolName, roles: MappingEngine | None = None
    ) -> list[Message]:
        if not isinstance(value, list) or not 1 <= len(value) <= 128:
            raise ValueError("Expected one or more messages")
        result = []
        content = "parts" if protocol == "gemini" else "content"
        for item in value:
            message = _object(item, {"role", content})
            role = roles.extract(message)["role"] if roles else message.get("role")
            allowed = (
                ("user", "assistant", "system")
                if protocol in ("openai", "canonical")
                else ("user", "assistant")
            )
            if not isinstance(role, str) or role not in allowed:
                raise UnsupportedFeature("Unsupported message role")
            if protocol == "canonical" and not isinstance(message.get(content), str):
                raise UnsupportedFeature("Canonical requests require text strings")
            result.append(Message(role, blocks=_blocks(message.get(content), protocol)))
        return result

    def _chat(self, payload: Any, protocol: ProtocolName) -> Normalized:
        data = _object(
            payload,
            {
                "model",
                "messages",
                "stream",
                "sensitivity",
                "max_output_tokens",
                "max_tokens",
                "max_completion_tokens",
                "temperature",
                "top_p",
                "stop",
                "stop_sequences",
                "reasoning_effort",
                "stream_options",
                "response_format",
                "extensions",
            },
        )
        sensitivity = data.get("sensitivity", "normal")
        if sensitivity not in ("normal", "confidential", "restricted"):
            raise ValueError("Invalid sensitivity")
        config = self._mappings["openai"].extract(data)
        limit_fields = {
            "max_output_tokens",
            "max_tokens",
            "max_completion_tokens",
        } & data.keys()
        if len(limit_fields) > 1 or {"stop", "stop_sequences"} <= data.keys():
            raise ValueError("Ambiguous generation options")
        if limit_fields:
            config["max_output_tokens"] = data[next(iter(limit_fields))]
        if "stop" in data:
            stop = data["stop"]
            config["stop_sequences"] = [stop] if isinstance(stop, str) else stop
        elif "stop_sequences" in data:
            config["stop_sequences"] = data["stop_sequences"]
        response_format: Literal["text"] | None = None
        if "response_format" in data:
            format_data = _object(data["response_format"], {"type"})
            if format_data.get("type") != "text":
                raise UnsupportedFeature("Only text response format is supported")
            response_format = "text"
        include_usage = None
        if "stream_options" in data:
            options = _object(data["stream_options"], {"include_usage"})
            include_usage = options.get("include_usage", False)
            if type(include_usage) is not bool or data.get("stream") is not True:
                raise ValueError("Invalid stream options")
        with measure("extension_validation_ms"):
            if "extensions" in data:
                if protocol != "canonical" or "reasoning_effort" in data:
                    raise UnsupportedFeature("Unsupported extension namespace")
                namespaces = _object(
                    data["extensions"], {"openai", "anthropic", "gemini"}
                )
            else:
                namespaces = {}
            effort = (
                _object(namespaces["openai"], {"reasoning_effort"}).get(
                    "reasoning_effort"
                )
                if "openai" in namespaces
                else data.get("reasoning_effort")
            )
            budget = (
                _object(namespaces["gemini"], {"thinking_budget"}).get(
                    "thinking_budget"
                )
                if "gemini" in namespaces
                else None
            )
            cache = (
                _object(namespaces["anthropic"], {"cache_control"}).get("cache_control")
                if "anthropic" in namespaces
                else None
            )
            if (
                ("openai" in namespaces or "reasoning_effort" in data)
                and effort is None
                or (
                    "gemini" in namespaces
                    and budget is None
                    or "anthropic" in namespaces
                    and cache is None
                )
            ):
                raise ValueError("Missing extension value")
            extensions = ProviderExtensions(effort, budget, cache)
        messages = self._messages(data.get("messages"), protocol)
        return Normalized(
            self._air(
                data.get("model"),
                messages,
                data.get("stream", False),
                config,
                extensions,
                include_usage=include_usage,
                response_format=response_format,
            ),
            sensitivity,
        )

    def _anthropic(self, payload: Any) -> Normalized:
        data = _object(
            payload,
            {
                "model",
                "messages",
                "system",
                "max_tokens",
                "stream",
                "temperature",
                "top_p",
                "stop_sequences",
                "cache_control",
            },
        )
        messages = self._messages(data.get("messages"), "anthropic")
        if "system" in data:
            messages.insert(
                0, Message("system", blocks=_blocks(data["system"], "anthropic"))
            )
        config = self._mappings["anthropic"].extract(data)
        if config.get("temperature", 0) > 1:
            raise ValueError("Temperature exceeds the protocol range")
        with measure("extension_validation_ms"):
            cache = None
            if "cache_control" in data:
                cache = _object(data["cache_control"], {"type"}).get("type")
                if cache != "ephemeral":
                    raise UnsupportedFeature("Unsupported cache control")
            extensions = ProviderExtensions(anthropic_cache=cache)
        return Normalized(
            self._air(
                data.get("model"),
                messages,
                data.get("stream", False),
                config,
                extensions,
            )
        )

    def _gemini(self, payload: Any, model: str, stream: bool) -> Normalized:
        data = _object(payload, {"contents", "systemInstruction", "generationConfig"})
        messages = self._messages(
            data.get("contents"), "gemini", self._mappings["gemini_roles"]
        )
        if "systemInstruction" in data:
            system = _object(data["systemInstruction"], {"role", "parts"})
            if system.get("role", "user") != "user":
                raise UnsupportedFeature("Unsupported system instruction role")
            messages.insert(
                0, Message("system", blocks=_blocks(system.get("parts"), "gemini"))
            )
        wire = _object(
            data.get("generationConfig", {}),
            {
                "maxOutputTokens",
                "temperature",
                "topP",
                "stopSequences",
                "thinkingConfig",
                "responseMimeType",
                "candidateCount",
            },
        )
        if "candidateCount" in wire and (
            type(wire["candidateCount"]) is not int or wire["candidateCount"] != 1
        ):
            raise UnsupportedFeature("Only one candidate is supported")
        mime = wire.get("responseMimeType", "text/plain")
        if mime != "text/plain":
            raise UnsupportedFeature("Only text response format is supported")
        with measure("extension_validation_ms"):
            budget = None
            if "thinkingConfig" in wire:
                thinking = _object(
                    wire["thinkingConfig"], {"thinkingBudget", "includeThoughts"}
                )
                if (
                    thinking.get("includeThoughts", False) is not False
                    or "thinkingBudget" not in thinking
                ):
                    raise UnsupportedFeature("Unsupported thinking configuration")
                budget = thinking["thinkingBudget"]
                if type(budget) is not int:
                    raise ValueError("Invalid thinking budget")
            extensions = ProviderExtensions(gemini_thinking_budget=budget)
        config = self._mappings["gemini"].extract(data)
        return Normalized(
            self._air(
                model,
                messages,
                stream,
                config,
                extensions,
                response_format="text" if "responseMimeType" in wire else None,
            )
        )


def response_usage(usage: Usage | None) -> dict[str, Any] | None:
    if usage is None:
        return None
    result: dict[str, Any] = {
        "prompt_tokens": usage.input_tokens,
        "completion_tokens": usage.output_tokens,
    }
    if usage.total_tokens is not None:
        result["total_tokens"] = usage.total_tokens
    if usage.reasoning_tokens is not None:
        result["completion_tokens_details"] = {
            "reasoning_tokens": usage.reasoning_tokens
        }
    if usage.cached_input_tokens is not None:
        result["prompt_tokens_details"] = {"cached_tokens": usage.cached_input_tokens}
    return result


def _anthropic_usage(usage: Usage | None) -> dict[str, Any]:
    result: dict[str, Any] = {"input_tokens": None, "output_tokens": None}
    if usage is not None:
        result["output_tokens"] = usage.output_tokens
        if usage.input_tokens is not None:
            result["input_tokens"] = max(
                0,
                usage.input_tokens
                - (usage.cached_input_tokens or 0)
                - (usage.cache_creation_input_tokens or 0),
            )
        if usage.cached_input_tokens is not None:
            result["cache_read_input_tokens"] = usage.cached_input_tokens
        if usage.cache_creation_input_tokens is not None:
            result["cache_creation_input_tokens"] = usage.cache_creation_input_tokens
    return result


def _gemini_usage(usage: Usage | None) -> dict[str, int]:
    if usage is None:
        return {}
    counts = {
        "promptTokenCount": usage.input_tokens,
        "candidatesTokenCount": usage.output_tokens - usage.reasoning_tokens
        if usage.output_tokens is not None
        and usage.reasoning_tokens is not None
        and usage.reasoning_tokens <= usage.output_tokens
        else usage.output_tokens,
        "thoughtsTokenCount": usage.reasoning_tokens,
        "cachedContentTokenCount": usage.cached_input_tokens,
        "totalTokenCount": usage.total_tokens,
    }
    return {key: value for key, value in counts.items() if value is not None}


def _finish(protocol: ProtocolName, reason: str) -> str:
    if protocol == "anthropic":
        return {
            FinishReason.STOP: "end_turn",
            FinishReason.STOP_SEQUENCE: "stop_sequence",
            FinishReason.LENGTH: "max_tokens",
            FinishReason.SAFETY: "refusal",
        }[FinishReason(reason)]
    if protocol == "gemini":
        return {
            FinishReason.STOP: "STOP",
            FinishReason.STOP_SEQUENCE: "STOP",
            FinishReason.LENGTH: "MAX_TOKENS",
            FinishReason.SAFETY: "SAFETY",
        }[FinishReason(reason)]
    if protocol == "openai" and reason == FinishReason.STOP_SEQUENCE:
        return FinishReason.STOP
    return reason


def error_body(protocol: ProtocolName, error: InferenceError) -> dict[str, Any]:
    if protocol == "anthropic":
        kind = {
            400: "invalid_request_error",
            401: "authentication_error",
            403: "permission_error",
            413: "request_too_large",
            422: "invalid_request_error",
            429: "rate_limit_error",
            503: "overloaded_error",
        }.get(error.status, "api_error")
        return {"type": "error", "error": {"type": kind, "message": error.message}}
    if protocol == "gemini":
        status = {
            400: "INVALID_ARGUMENT",
            401: "UNAUTHENTICATED",
            403: "PERMISSION_DENIED",
            408: "DEADLINE_EXCEEDED",
            413: "RESOURCE_EXHAUSTED",
            422: "INVALID_ARGUMENT",
            429: "RESOURCE_EXHAUSTED",
            503: "UNAVAILABLE",
            504: "DEADLINE_EXCEEDED",
        }.get(error.status, "INTERNAL")
        return {
            "error": {"code": error.status, "status": status, "message": error.message}
        }
    body = {"code": error.code, "message": error.message}
    if protocol == "openai":
        body["type"] = "invalid_request_error" if error.status < 500 else "server_error"
    return {"error": body}


def sse(data: dict[str, Any], event: str | None = None) -> str:
    prefix = f"event: {event}\n" if event else ""
    return f"{prefix}data: {json.dumps(data)}\n\n"


class ResponseWriter:
    def __init__(
        self, protocol: ProtocolName, request_id: str, request: InferenceRequest
    ) -> None:
        self.protocol = protocol
        self.id = request_id
        self.model = request.model
        self.include_usage = request.include_stream_usage
        self.created = int(time.time())
        self.started = False
        self.open_block: int | None = None

    def _anthropic_message(
        self,
        content: list[dict[str, Any]],
        usage: dict[str, Any],
        finish: str | None = None,
        stop_sequence: str | None = None,
    ) -> dict[str, Any]:
        return {
            "id": f"msg_{self.id}",
            "type": "message",
            "role": "assistant",
            "model": self.model,
            "content": content,
            "stop_reason": finish,
            "stop_sequence": stop_sequence,
            "usage": usage,
        }

    def buffered(self, result: InferenceResponse) -> dict[str, Any]:
        finish = _finish(self.protocol, result.finish_reason)
        usage = response_usage(result.usage)
        if self.protocol == "anthropic":
            texts = [block.text for block in result.blocks] or [result.content]
            return self._anthropic_message(
                [{"type": "text", "text": text} for text in texts if text],
                _anthropic_usage(result.usage),
                finish,
                result.stop_sequence,
            )
        if self.protocol == "gemini":
            response = self._gemini(result.content, finish, result.usage)
            if result.blocks:
                response["candidates"][0]["content"] = {
                    "role": "model",
                    "parts": [{"text": block.text} for block in result.blocks],
                }
            return response
        if self.protocol == "openai":
            return {
                "id": self.id,
                "object": "chat.completion",
                "created": self.created,
                "model": self.model,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": result.content},
                        "finish_reason": finish,
                    }
                ],
                "usage": usage,
            }
        data = {"model": self.model, "content": result.content, "usage": usage}
        if finish != "stop":
            data["finish_reason"] = finish
        return data

    def _gemini(
        self, text: str, finish: str | None, usage: Usage | None
    ) -> dict[str, Any]:
        candidate: dict[str, Any] = {"index": 0}
        if text or finish is None:
            candidate["content"] = {"role": "model", "parts": [{"text": text}]}
        if finish is not None:
            candidate["finishReason"] = finish
        result: dict[str, Any] = {
            "responseId": self.id,
            "modelVersion": self.model,
            "candidates": [candidate],
        }
        if counts := _gemini_usage(usage):
            result["usageMetadata"] = counts
        return result

    def event(self, event: StreamEvent) -> tuple[str, ...]:
        with measure("inbound_stream_event_ms", count=True):
            return self._event(event)

    def _event(self, event: StreamEvent) -> tuple[str, ...]:
        if event.kind not in (
            "content",
            "done",
            "content_block_start",
            "content_block_end",
        ):
            return ()
        if self.protocol == "anthropic":
            return self._anthropic_event(event)
        if event.kind in ("content_block_start", "content_block_end"):
            return ()
        done = event.kind == "done"
        finish = _finish(self.protocol, event.finish_reason) if done else None
        if self.protocol == "gemini":
            return (sse(self._gemini(event.content, finish, event.usage)),)
        if self.protocol == "openai":
            base = {
                "id": self.id,
                "object": "chat.completion.chunk",
                "created": self.created,
                "model": self.model,
            }
            delta = {} if done else {"content": event.content}
            if not done and not self.started:
                delta["role"] = "assistant"
            self.started = True
            frame = sse(
                {
                    **base,
                    "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
                }
            )
            if not done:
                return (frame,)
            usage = (
                (sse({**base, "choices": [], "usage": response_usage(event.usage)}),)
                if event.usage and self.include_usage is not False
                else ()
            )
            return (frame, *usage, "data: [DONE]\n\n")
        data: dict[str, Any] = {"type": event.kind, "content": event.content}
        if done and finish != "stop":
            data["finish_reason"] = finish
        if done and event.usage is not None:
            data["usage"] = response_usage(event.usage)
        return (sse(data),)

    def _anthropic_event(self, event: StreamEvent) -> tuple[str, ...]:
        def frame(kind: str, **fields: Any) -> str:
            return sse({"type": kind, **fields}, kind)

        frames = []
        if not self.started:
            self.started = True
            usage = _anthropic_usage(event.usage)
            if event.kind == "done" or usage["output_tokens"] is None:
                usage["output_tokens"] = 0
            frames.append(
                frame(
                    "message_start",
                    message=self._anthropic_message([], usage),
                )
            )
        if event.kind in ("content_block_start", "content") and self.open_block is None:
            frames.append(
                frame(
                    "content_block_start",
                    index=event.block_index,
                    content_block={"type": "text", "text": ""},
                )
            )
            self.open_block = event.block_index
        if event.kind == "content":
            frames.append(
                frame(
                    "content_block_delta",
                    index=event.block_index,
                    delta={"type": "text_delta", "text": event.content},
                )
            )
        if event.kind in ("content_block_end", "done") and self.open_block is not None:
            frames.append(frame("content_block_stop", index=self.open_block))
            self.open_block = None
        if event.kind == "done":
            frames.extend(
                (
                    frame(
                        "message_delta",
                        delta={
                            "stop_reason": _finish("anthropic", event.finish_reason),
                            "stop_sequence": event.stop_sequence,
                        },
                        usage=_anthropic_usage(event.usage),
                    ),
                    frame("message_stop"),
                )
            )
        return tuple(frames)
