"""Deterministic OpenAI-compatible mock. No model calls, secrets, or upstream traffic."""

import argparse
import asyncio
import json

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse


def create_mock(*, delay=0.025, tokens=(32, 8), record=False, timeout_delay=2.0):
    app = FastAPI()
    app.state.requests = []
    usage = {"prompt_tokens": tokens[0], "completion_tokens": tokens[1]}

    @app.post("/v1/chat/completions")
    async def inference(request: Request):
        payload = await request.json()
        if record:
            app.state.requests.append(payload)
        model = payload["model"]
        await asyncio.sleep(timeout_delay if model == "timeout" else delay)
        if model in ("failure", "rate_limit", "permanent"):
            status = {"failure": 503, "rate_limit": 429, "permanent": 400}[model]
            headers = {"Retry-After": "0"} if model == "rate_limit" else None
            return JSONResponse({"error": {"code": model}}, status, headers=headers)
        if model == "echo":
            output = payload["messages"][-1]["content"]
            chunks = [output[index : index + 7] for index in range(0, len(output), 7)]
        else:
            output = "Benchmark response."
            chunks = ["Benchmark ", "response."]

        if not payload.get("stream"):
            return {
                "choices": [{"message": {"content": output}, "finish_reason": "stop"}],
                "usage": usage,
            }

        async def events():
            for content in chunks:
                yield f"data: {json.dumps({'choices': [{'delta': {'content': content}}]})}\n\n"
                if model == "interrupted":
                    return
                await asyncio.sleep(delay / 2 / max(len(chunks), 1))
            yield 'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n'
            if (payload.get("stream_options") or {}).get("include_usage"):
                yield f"data: {json.dumps({'choices': [], 'usage': usage})}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(events(), media_type="text/event-stream")

    if record:

        @app.get("/test/recordings")
        async def recordings():
            return app.state.requests

    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8443)
    parser.add_argument("--cert", required=True)
    parser.add_argument("--key", required=True)
    parser.add_argument("--delay", type=float, default=0.025)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    uvicorn.run(
        create_mock(delay=args.delay, record=args.record),
        host=args.host,
        port=args.port,
        ssl_certfile=args.cert,
        ssl_keyfile=args.key,
        access_log=False,
    )


if __name__ == "__main__":
    main()
