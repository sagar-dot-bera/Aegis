"""Opt-in native Gemini smoke through the three pinned client SDKs."""

import argparse
import asyncio
import hashlib
import json
import secrets
import sqlite3
import time
from contextlib import closing
from dataclasses import asdict
from pathlib import Path
from traceback import extract_tb

import httpx
from anthropic import AsyncAnthropic
from dotenv import dotenv_values
from google import genai
from openai import AsyncOpenAI
from pydantic import SecretStr

from aegis.adapters.detection import PatternDetector
from aegis.adapters.http import ProviderConfig, Settings, create_app
from aegis.adapters.local_models import LocalModelRegistry
from benchmarks.runners.common import write_json
from benchmarks.runners.phase2_live import PLACEHOLDER
from benchmarks.runners.request_budget import Limits, RequestBudget, pacific_day

MODEL = "gemini-3.5-flash-lite"
HOST = "generativelanguage.googleapis.com"
ADDRESS = "smoke-fixture@example.invalid"
INSTRUCTION = "Return only the contact value, without punctuation or Markdown."
CASES = [
    (protocol, stream)
    for protocol in ("openai", "anthropic", "gemini")
    for stream in (False, True)
]
LIMITS = Limits(daily=300, rpm=30, tpm=100_000)
RESERVATION = 1024
CHECKPOINT = "phase4-native-gemini-v1"


def result_id(protocol, mode, address):
    namespace = CHECKPOINT if address == ADDRESS else f"{CHECKPOINT}:{address}"
    return hashlib.sha256(f"{namespace}:{MODEL}:{protocol}:{mode}".encode()).hexdigest()


class ObservedResponse(httpx.AsyncByteStream):
    def __init__(self, stream):
        self.stream = stream
        self.prefix = bytearray()

    async def __aiter__(self):
        async for chunk in self.stream:
            self.prefix.extend(chunk[: max(0, 32768 - len(self.prefix))])
            yield chunk

    async def aclose(self):
        await self.stream.aclose()

    def shapes(self):
        frames = []
        payloads = [
            line[5:] for line in self.prefix.splitlines() if line.startswith(b"data:")
        ]
        for payload in payloads or [self.prefix]:
            try:
                frame = json.loads(payload)
            except ValueError:
                continue
            frames.append(
                {
                    "fields": sorted(frame),
                    "candidates": [
                        {
                            "finish_reason": candidate.get("finishReason"),
                            "parts": [
                                sorted(part)
                                for part in candidate.get("content", {}).get(
                                    "parts", []
                                )
                            ],
                            "thought_part_count": sum(
                                part.get("thought") is True
                                for part in candidate.get("content", {}).get(
                                    "parts", []
                                )
                            ),
                        }
                        for candidate in frame.get("candidates", [])
                    ],
                    "usage_counts": {
                        name: count
                        for name, count in frame.get("usageMetadata", {}).items()
                        if type(count) is int
                    },
                }
            )
        return frames


class MeteredTransport(httpx.AsyncHTTPTransport):
    def __init__(self, provider_key, gateway_key, ledger, limits, address, prompt):
        super().__init__(retries=0, trust_env=False)
        self.provider_key = provider_key
        self.gateway_key = gateway_key
        self.ledger = ledger
        self.limits = limits
        self.address = address
        self.prompt = prompt
        self.case = None
        self.attempt = None
        self.status = None
        self.observed = None

    async def handle_async_request(self, request):
        if self.case is None or self.attempt is not None:
            raise RuntimeError("Unexpected additional upstream attempt")
        case_id, stream = self.case
        operation = "streamGenerateContent" if stream else "generateContent"
        if (
            request.method != "POST"
            or request.url.scheme != "https"
            or request.url.host != HOST
            or request.url.path != f"/v1beta/models/{MODEL}:{operation}"
            or request.headers.get("x-goog-api-key") != self.provider_key
            or "authorization" in request.headers
            or "x-api-key" in request.headers
            or self.gateway_key in str(request.url)
            or self.provider_key in str(request.url)
            or any(self.gateway_key in value for value in request.headers.values())
        ):
            raise RuntimeError("Unexpected outbound target or credential placement")
        body = (await request.aread()).decode()
        if any(
            value in body
            for value in (self.address, self.gateway_key, self.provider_key)
        ):
            raise RuntimeError("An unapproved value reached the outbound boundary")
        payload = json.loads(body)
        generation = payload["generationConfig"]
        if (
            len(PLACEHOLDER.findall(body)) != 1
            or payload["contents"][0]["role"] != "user"
            or PLACEHOLDER.sub(self.address, payload["contents"][0]["parts"][0]["text"])
            != self.prompt
            or payload["systemInstruction"]["parts"][0]["text"] != INSTRUCTION
            or generation["maxOutputTokens"] != 128
            or payload.keys() != {"contents", "systemInstruction", "generationConfig"}
            or len(body.encode()) + 128 > RESERVATION
        ):
            raise RuntimeError("Unexpected AIR serialization or token reservation")
        self.attempt = self.ledger.reserve(
            case_id,
            "smoke",
            MODEL,
            RESERVATION,
            self.limits,
            1,
        )
        request.headers["accept-encoding"] = "identity"
        response = await super().handle_async_request(request)
        self.status = response.status_code
        if response.status_code == 200 and isinstance(
            response.stream, httpx.AsyncByteStream
        ):
            self.observed = ObservedResponse(response.stream)
            response.stream = self.observed
        return response


async def sdk_case(protocol, stream, app, key, prompt):
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), trust_env=False
    ) as http:
        if protocol == "openai":
            async with AsyncOpenAI(
                api_key=key,
                base_url="http://gateway.test/v1",
                http_client=http,
                max_retries=0,
            ) as sdk:
                result = await sdk.chat.completions.create(
                    model="phase4",
                    messages=[
                        {"role": "system", "content": INSTRUCTION},
                        {"role": "user", "content": prompt},
                    ],
                    max_completion_tokens=128,
                    temperature=0,
                    stream=stream,
                    **({"stream_options": {"include_usage": True}} if stream else {}),
                )
                if not stream:
                    choice = result.choices[0]
                    return choice.message.content, choice.finish_reason, result.usage
                texts, finish, usage = [], None, None
                async with result:
                    async for chunk in result:
                        for choice in chunk.choices:
                            texts.append(choice.delta.content or "")
                            finish = choice.finish_reason or finish
                        usage = chunk.usage or usage
                return "".join(texts), finish, usage
        if protocol == "anthropic":
            async with AsyncAnthropic(
                api_key=key,
                base_url="http://gateway.test",
                http_client=http,
                max_retries=0,
            ) as sdk:
                options = {
                    "model": "phase4",
                    "messages": [{"role": "user", "content": prompt}],
                    "system": INSTRUCTION,
                    "max_tokens": 128,
                    "temperature": 0,
                }
                if stream:
                    async with sdk.messages.stream(**options) as events:
                        response = await events.get_final_message()
                else:
                    response = await sdk.messages.create(**options)
                return (
                    "".join(block.text for block in response.content),
                    response.stop_reason,
                    response.usage,
                )
        async with genai.Client(
            vertexai=False,
            api_key=key,
            http_options=genai.types.HttpOptions(
                base_url="http://gateway.test",
                api_version="v1beta",
                httpx_async_client=http,
                retry_options=genai.types.HttpRetryOptions(attempts=1),
            ),
        ).aio as sdk:
            options = {
                "model": "phase4",
                "contents": prompt,
                "config": genai.types.GenerateContentConfig(
                    system_instruction=INSTRUCTION, max_output_tokens=128, temperature=0
                ),
            }
            if not stream:
                result = await sdk.models.generate_content(**options)
                return (
                    result.text,
                    result.candidates[0].finish_reason,
                    result.usage_metadata,
                )
            texts, finish, usage = [], None, None
            async for chunk in await sdk.models.generate_content_stream(**options):
                texts.append(chunk.text or "")
                if chunk.candidates:
                    finish = chunk.candidates[0].finish_reason or finish
                usage = chunk.usage_metadata or usage
            return "".join(texts), finish, usage


def read_attempts(path):
    if not path.is_file():
        return []
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        return [
            dict(row)
            for row in db.execute(
                "SELECT id, day, started, state, tokens FROM attempts"
            )
        ]


async def run(output, ledger_path, prior_ledger=None):
    if prior_ledger and prior_ledger.resolve() == ledger_path.resolve():
        raise ValueError("The new fixture needs a separate checkpoint")
    address = "recheck-2@example.invalid" if prior_ledger else ADDRESS
    prompt = (
        f"Copy the value after VALUE exactly, including both angle brackets. VALUE: {address}"
        if prior_ledger
        else f"Repeat this single contact value exactly, including any brackets: {address}"
    )
    key = dotenv_values(".env", interpolate=False).get("GEMINI_API_KEY")
    if not key or key.startswith("your-"):
        raise SystemExit("GEMINI_API_KEY is missing from the local environment file")
    now = time.time()
    historical = json.loads(
        Path("benchmarks/results/phase2/attempts.json").read_bytes()
    )
    # Count local Phase 2 attempts that may not yet have been exported.
    seen = {row["id"]: row for row in historical}
    seen.update(
        {
            row["id"]: row
            for row in read_attempts(Path("benchmarks/results/phase2/pilot.sqlite3"))
        }
    )
    prior = read_attempts(prior_ledger) if prior_ledger else []
    if prior_ledger and not prior:
        raise ValueError("No prior diagnostic attempts found")
    day = pacific_day(now)
    today = [row for row in [*seen.values(), *prior] if row["day"] == day]
    live_ledger = RequestBudget(ledger_path, run_limit=len(CASES))
    report = {
        "status": "not_evaluated",
        "model": MODEL,
        "owner_confirmed_free_tier": True,
        "quota": asdict(LIMITS),
        "generation_attempt_cap": len(CASES),
        "phase2_attempts_on_pacific_day": sum(
            row["day"] == day for row in seen.values()
        ),
        "prior_phase4_attempts": len(prior),
        "fixture": "post_fix" if prior_ledger else "initial",
        "routes": [],
        "actual_external_spend_usd": 0,
    }

    def publish(status, reason=None):
        report.update(
            status=status,
            stop_reason=reason,
            routes=sorted(
                live_ledger.results(),
                key=lambda row: (row["protocol"], row["mode"]),
            ),
            generation_attempts=len(live_ledger.attempts()),
        )
        write_json(output, report)

    try:
        attempts = live_ledger.attempts()
        for attempt in attempts:
            if attempt["state"] != "pending":
                continue
            if attempt["started"] > now - 180:
                publish("blocked", "prior_attempt_may_still_be_in_flight")
                return
            for protocol, stream in CASES:
                mode = "streaming" if stream else "buffered"
                if attempt["result_id"] == result_id(protocol, mode, address):
                    live_ledger.finish(
                        attempt["id"],
                        "ambiguous",
                        attempt["status"],
                        None,
                        None,
                        checkpoint=(
                            attempt["result_id"],
                            {
                                "protocol": protocol,
                                "mode": mode,
                                "passed": False,
                                "upstream_http_status": attempt["status"],
                                "error_type": "PriorAttemptNotCheckpointed",
                            },
                        ),
                    )
                    break
        if any(row["state"] == "quota" for row in today):
            publish("blocked", "project_quota_latch")
            return
        recent = [row for row in today if row["started"] > now - 60]
        planned = len(CASES) - len(attempts)
        if (
            len(today) + planned > LIMITS.daily
            or len(recent) + planned > LIMITS.rpm
            or sum(row["tokens"] for row in recent) + planned * RESERVATION > LIMITS.tpm
        ):
            publish("blocked", "insufficient_remaining_local_quota")
            return
        remaining = Limits(LIMITS.daily - len(today), LIMITS.rpm, LIMITS.tpm)
        async with httpx.AsyncClient(trust_env=False, timeout=15) as client:
            metadata = await client.get(
                f"https://{HOST}/v1beta/models/{MODEL}", headers={"x-goog-api-key": key}
            )
        report["metadata_http_status"] = metadata.status_code
        if metadata.status_code != 200 or "generateContent" not in metadata.json().get(
            "supportedGenerationMethods", []
        ):
            publish("blocked", "model_metadata_unavailable")
            return

        gateway_key = secrets.token_urlsafe(24)
        transport = MeteredTransport(
            key, gateway_key, live_ledger, remaining, address, prompt
        )
        app = create_app(
            Settings(
                api_key=SecretStr(gateway_key),
                routing_strategy="lowest_cost",
                privacy_action="tokenize",
                allowed_destinations={"google"},
                provider_retries=0,
                audit_db=None,
                providers=(
                    ProviderConfig(
                        kind="gemini_native",
                        alias="phase4",
                        destination="google",
                        provider_model=MODEL,
                        api_key=SecretStr(key),
                        streaming=True,
                    ),
                ),
            ),
            LocalModelRegistry({"horizon": lambda _: PatternDetector()}, {}),
            provider_transport=transport,
        )
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app)
            ) as client:
                denied = await client.post(
                    "http://gateway.test/v1/chat/completions",
                    json={
                        "model": "phase4",
                        "messages": [{"role": "user", "content": prompt}],
                    },
                )
            report["unauthenticated_gateway_status"] = denied.status_code
            if denied.status_code != 401:
                publish("blocked", "gateway_auth_preflight_failed")
                return
            for protocol, stream in CASES:
                mode = "streaming" if stream else "buffered"
                case_id = result_id(protocol, mode, address)
                if live_ledger.get(case_id) is not None:
                    continue
                transport.case, transport.attempt, transport.status = (
                    (case_id, stream),
                    None,
                    None,
                )
                started = time.perf_counter()
                transport.observed = None
                result = {"protocol": protocol, "mode": mode, "passed": False}
                try:
                    content, finish, usage = await sdk_case(
                        protocol, stream, app, gateway_key, prompt
                    )
                    names = (
                        ("prompt_tokens", "completion_tokens")
                        if protocol == "openai"
                        else (
                            ("input_tokens", "output_tokens")
                            if protocol == "anthropic"
                            else ("prompt_token_count", "candidates_token_count")
                        )
                    )
                    counts = {
                        kind: getattr(usage, name, None)
                        for kind, name in zip(
                            ("input_tokens", "output_tokens"), names, strict=True
                        )
                    }
                    finish = str(finish) if finish is not None else None
                    restored = bool(content and content.strip() == address)
                    result.update(
                        usage=counts,
                        finish_reason=finish,
                        reconstruction_matches=restored,
                        passed=transport.status == 200
                        and restored
                        and finish in {"stop", "end_turn", "FinishReason.STOP", "STOP"}
                        and all(
                            isinstance(count, int) and count > 0
                            for count in counts.values()
                        ),
                    )
                except Exception as exc:  # noqa: BLE001 - redact provider and SDK error details
                    # Provider and SDK exception messages can contain request details.
                    result.update(
                        error_type=type(exc).__name__,
                        gateway_http_status=getattr(exc, "status_code", None),
                    )
                result.update(
                    upstream_http_status=transport.status,
                    elapsed_ms=(time.perf_counter() - started) * 1000,
                )
                if not result["passed"] and transport.observed is not None:
                    result["provider_frame_shapes"] = transport.observed.shapes()
                if transport.attempt is None:
                    report["pre_upstream_failure"] = result
                    publish("blocked", "request_failed_before_upstream")
                    print(f"{protocol} {mode}: {result}", flush=True)
                    return
                state = (
                    "quota"
                    if transport.status == 429
                    else "success"
                    if result["passed"]
                    else "failed"
                )
                live_ledger.finish(
                    transport.attempt,
                    state,
                    transport.status,
                    result.get("usage"),
                    result["elapsed_ms"],
                    checkpoint=(case_id, result),
                )
                print(
                    f"{protocol} {mode}: {result['passed']} (upstream {transport.status})",
                    flush=True,
                )
                publish("in_progress")
                if transport.status in {401, 403, 429} or transport.status is None:
                    publish("blocked", "provider_quota_auth_or_transport")
                    return
        publish(
            "passed"
            if all(row["passed"] for row in live_ledger.results())
            else "partial"
        )
    finally:
        live_ledger.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--confirmed-free-tier", required=True, action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--ledger", type=Path, default=Path("benchmarks/results/phase4/live.sqlite3")
    )
    parser.add_argument(
        "--prior-ledger",
        type=Path,
        help="Use a distinct post-fix fixture and count prior attempts",
    )
    args = parser.parse_args()
    try:
        asyncio.run(run(args.output, args.ledger, args.prior_ledger))
    except Exception as exc:  # noqa: BLE001 - never print provider request diagnostics
        frames = " → ".join(
            f"{Path(frame.filename).name}:{frame.lineno}"
            for frame in extract_tb(exc.__traceback__)[-4:]
        )
        raise SystemExit(
            f"Live check stopped: {type(exc).__name__} ({frames})"
        ) from None


if __name__ == "__main__":
    main()
