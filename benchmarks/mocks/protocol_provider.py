"""In-process recording provider for Phase 3; never opens a network connection."""

import asyncio
import json
from collections.abc import AsyncIterator
from typing import Any

import httpx


class Fragmented(httpx.AsyncByteStream):
    def __init__(self, body: bytes, width: int) -> None:
        self.body = body
        self.width = width

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for offset in range(0, len(self.body), self.width):
            yield self.body[offset : offset + self.width]


def event(data: dict[str, Any], kind: str | None = None) -> str:
    prefix = f"event: {kind}\r\n" if kind else ""
    return f"{prefix}data: {json.dumps(data, ensure_ascii=False)}\r\n\r\n"


class RecordingProvider:
    def __init__(self, *, width: int = 4096) -> None:
        self.calls: list[tuple[httpx.Request, dict[str, Any]]] = []
        self.width = width
        self.status = 200
        self.delay = 0.0
        self.broken_stream = False
        self.invalid_order = False
        self.text = "réponse"
        self.gemini_thought_signature: str | None = None

    async def handle(self, request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        self.calls.append((request, payload))
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.status != 200:
            return httpx.Response(
                self.status, json={"error": "raw provider credential sentinel"}
            )
        if request.url.path.endswith("/messages"):
            return self.anthropic(payload)
        if (
            ":generateContent" in request.url.path
            or ":streamGenerateContent" in request.url.path
        ):
            return self.gemini("streamGenerateContent" in request.url.path)
        return self.openai(payload)

    def stream(self, frames: list[str]) -> httpx.Response:
        if self.broken_stream:
            frames = frames[:-1]
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=Fragmented("".join(frames).encode(), self.width),
        )

    def openai(self, payload: dict[str, Any]) -> httpx.Response:
        usage = {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}
        if not payload.get("stream"):
            return httpx.Response(
                200,
                json={
                    "id": "provider-id",
                    "model": "provider-reported",
                    "choices": [
                        {"message": {"content": self.text}, "finish_reason": "stop"}
                    ],
                    "usage": usage,
                },
            )
        frames = [
            event({"choices": [{"delta": {"content": part}, "finish_reason": None}]})
            for part in (self.text[:2], self.text[2:])
        ]
        frames.append(
            event({"choices": [{"delta": {}, "finish_reason": "stop"}], "usage": usage})
        )
        if payload.get("stream_options", {}).get("include_usage"):
            frames.append(event({"choices": [], "usage": usage}))
        frames.append("data: [DONE]\r\n\r\n")
        return self.stream(frames)

    def anthropic(self, payload: dict[str, Any]) -> httpx.Response:
        usage = {"input_tokens": 3, "output_tokens": 2}
        parts = (self.text[:2], self.text[2:])
        if not payload.get("stream"):
            return httpx.Response(
                200,
                json={
                    "id": "msg_provider",
                    "model": "provider-reported",
                    "stop_reason": "end_turn",
                    "content": [{"type": "text", "text": part} for part in parts],
                    "usage": usage,
                },
            )
        raw = [
            (
                "message_start",
                {
                    "message": {
                        "role": "assistant",
                        "content": [],
                        "usage": {"input_tokens": 3, "output_tokens": 0},
                    }
                },
            )
        ]
        for index, part in enumerate(parts):
            raw.extend(
                [
                    (
                        "content_block_start",
                        {"index": index, "content_block": {"type": "text", "text": ""}},
                    ),
                    (
                        "content_block_delta",
                        {"index": index, "delta": {"type": "text_delta", "text": part}},
                    ),
                    ("content_block_stop", {"index": index}),
                ]
            )
        raw.extend(
            [
                (
                    "message_delta",
                    {
                        "delta": {"stop_reason": "end_turn"},
                        "usage": {"output_tokens": 2},
                    },
                ),
                ("message_stop", {}),
            ]
        )
        if self.invalid_order:
            raw = raw[1:]
        return self.stream([event({"type": name, **data}, name) for name, data in raw])

    def gemini(self, stream: bool) -> httpx.Response:
        usage = {"promptTokenCount": 3, "candidatesTokenCount": 2, "totalTokenCount": 5}

        def part(text: str, **fields: Any) -> dict[str, Any]:
            payload = {"text": text}
            if self.gemini_thought_signature is not None and "finishReason" in fields:
                payload["thoughtSignature"] = self.gemini_thought_signature
            return {
                "candidates": [
                    {"content": {"role": "model", "parts": [payload]}, **fields}
                ]
            }

        if not stream:
            return httpx.Response(
                200,
                json={**part(self.text, finishReason="STOP"), "usageMetadata": usage},
            )
        return self.stream(
            [
                event(part(self.text[:2])),
                event(
                    {**part(self.text[2:], finishReason="STOP"), "usageMetadata": usage}
                ),
                event({"usageMetadata": usage}),
            ]
            if not self.broken_stream
            else [event(part(self.text[:2])), event({"usageMetadata": usage})]
        )
