import asyncio
import json
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import Event

import httpx
import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr, ValidationError

from aegis.adapters.detection import PatternDetector
from aegis.adapters.http import ProviderConfig, Settings, create_app
from aegis.adapters.inbound import InboundRegistry
from aegis.adapters.local_models import LocalModelRegistry
from aegis.adapters.provider_sse import read_events
from aegis.adapters.translation import MappingEngine
from aegis.adapters.vault import MemoryVault
from aegis.application.privacy import PrivacyProcessor, Rule, combine_rules
from aegis.domain.contracts import (
    Capability,
    Message,
    PrivacyAction,
    ProviderExtensions,
    RequestContext,
)
from benchmarks.mocks.protocol_provider import Fragmented, RecordingProvider

KINDS = ("openai_compatible", "anthropic", "gemini_native", "gemini")
PROTOCOLS = ("openai", "anthropic", "gemini", "canonical")


def provider(kind, *, alias="example", destination="allowed", **settings):
    return ProviderConfig(
        alias=alias,
        destination=destination,
        provider_model="provider-model",
        kind=kind,
        api_key=SecretStr("upstream-only"),
        base_url="https://mock.example/v1" if kind == "openai_compatible" else None,
        streaming=True,
        stream_usage=kind in ("openai_compatible", "gemini"),
        **settings,
    )


def gateway(mock, *providers, **settings):
    config = Settings(
        api_key=SecretStr("gateway-only"),
        routing_strategy="lowest_cost",
        privacy_action=settings.pop("privacy_action", "redact"),
        allowed_destinations={"allowed"},
        providers=providers,
        **settings,
    )
    return TestClient(
        create_app(
            config,
            LocalModelRegistry({"horizon": lambda _: PatternDetector()}, {}),
            provider_transport=httpx.MockTransport(mock.handle),
        )
    )


def wire(protocol, stream=False, model="example"):
    if protocol == "gemini":
        operation = "streamGenerateContent?alt=sse" if stream else "generateContent"
        return (
            f"/v1beta/models/{model}:{operation}",
            {"x-goog-api-key": "gateway-only"},
            {
                "systemInstruction": {
                    "parts": [{"text": "alice@"}, {"text": "example.com"}]
                },
                "contents": [
                    {"role": role, "parts": [{"text": text}]}
                    for role, text in [
                        ("user", "first"),
                        ("model", "reply"),
                        ("user", "last"),
                    ]
                ],
                "generationConfig": {
                    "maxOutputTokens": 8,
                    "temperature": 0.3,
                    "topP": 0.9,
                    "stopSequences": ["FIN"],
                },
            },
        )
    if protocol == "anthropic":
        return (
            "/v1/messages",
            {"x-api-key": "gateway-only", "anthropic-version": "2023-06-01"},
            {
                "model": model,
                "stream": stream,
                "max_tokens": 8,
                "temperature": 0.3,
                "top_p": 0.9,
                "stop_sequences": ["FIN"],
                "system": [
                    {"type": "text", "text": "alice@"},
                    {"type": "text", "text": "example.com"},
                ],
                "messages": [
                    {"role": role, "content": text}
                    for role, text in [
                        ("user", "first"),
                        ("assistant", "reply"),
                        ("user", "last"),
                    ]
                ],
            },
        )
    path = "/v1/inference" if protocol == "canonical" else "/v1/chat/completions"
    system = (
        "alice@example.com"
        if protocol == "canonical"
        else [
            {"type": "text", "text": "alice@"},
            {"type": "text", "text": "example.com"},
        ]
    )
    return (
        path,
        {"Authorization": "Bearer gateway-only"},
        {
            "model": model,
            "stream": stream,
            "max_output_tokens": 8,
            "temperature": 0.3,
            "top_p": 0.9,
            "stop": ["FIN"],
            "messages": [
                {"role": role, "content": text}
                for role, text in [
                    ("system", system),
                    ("user", "first"),
                    ("assistant", "reply"),
                    ("user", "last"),
                ]
            ],
        },
    )


def post(client, request):
    path, headers, payload = request
    return client.post(path, headers=headers, json=payload)


@pytest.mark.parametrize("protocol", PROTOCOLS)
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("stream", (False, True))
def test_cross_protocol_text(protocol, kind, stream):
    mock = RecordingProvider(width=7)
    with gateway(mock, provider(kind)) as client:
        result = post(client, wire(protocol, stream, model="auto"))
        metrics = client.get(
            "/metrics", headers={"Authorization": "Bearer gateway-only"}
        )
    assert result.status_code == 200, result.text
    upstream, payload = mock.calls[0]
    assert len(mock.calls) == 1
    assert 'aegis_reported_tokens_total{direction="input"} 3\n' in metrics.text
    assert 'aegis_reported_tokens_total{direction="output"} 2\n' in metrics.text
    auth_header, credential = {
        "anthropic": ("x-api-key", "upstream-only"),
        "gemini_native": ("x-goog-api-key", "upstream-only"),
    }.get(kind, ("authorization", "Bearer upstream-only"))
    assert upstream.headers[auth_header] == credential
    assert all("gateway-only" not in value for value in upstream.headers.values())
    assert not {"alice@", "example.com"}.intersection(
        {fragment for fragment in ("alice@", "example.com") if fragment in str(payload)}
    )
    assert "[REDACTED]" in str(payload)
    assert all(word in str(payload) for word in ("first", "reply", "last"))
    if kind == "gemini_native":
        assert payload["generationConfig"] == {
            "maxOutputTokens": 8,
            "temperature": 0.3,
            "topP": 0.9,
            "stopSequences": ["FIN"],
        }
        assert payload["contents"][1]["role"] == "model"
    else:
        assert payload["temperature"] == 0.3
        assert payload["max_tokens"] == 8
        assert payload["top_p"] == 0.9
        assert payload["stop_sequences" if kind == "anthropic" else "stop"] == ["FIN"]
    if not stream:
        response = result.json()
        if protocol == "gemini":
            assert response["modelVersion"] == "auto"
            text = "".join(
                part["text"] for part in response["candidates"][0]["content"]["parts"]
            )
            assert response["usageMetadata"]["promptTokenCount"] == 3
        elif protocol == "anthropic":
            assert response["model"] == "auto"
            text = "".join(part["text"] for part in response["content"])
            assert response["usage"]["output_tokens"] == 2
        elif protocol == "openai":
            assert response["model"] == "auto"
            text = response["choices"][0]["message"]["content"]
            assert response["usage"]["prompt_tokens"] == 3
        else:
            assert response["model"] == "auto"
            text = response["content"]
            assert response["usage"]["completion_tokens"] == 2
    else:
        frames = [
            json.loads(line[6:])
            for line in result.text.splitlines()
            if line.startswith("data: ") and line != "data: [DONE]"
        ]
        assert all("error" not in frame for frame in frames), frames
        if protocol == "gemini":
            text = "".join(
                part["text"]
                for frame in frames
                for candidate in frame["candidates"]
                for part in candidate.get("content", {}).get("parts", [])
            )
            assert frames[-1]["candidates"][0]["finishReason"] == "STOP"
            assert frames[-1]["usageMetadata"]["totalTokenCount"] == 5
        elif protocol == "anthropic":
            text = "".join(
                frame["delta"]["text"]
                for frame in frames
                if frame["type"] == "content_block_delta"
            )
            assert frames[-1]["type"] == "message_stop"
            assert frames[-2]["usage"]["output_tokens"] == 2
        elif protocol == "openai":
            text = "".join(
                choice["delta"].get("content", "")
                for frame in frames
                for choice in frame["choices"]
            )
            assert result.text.endswith("data: [DONE]\n\n")
        else:
            text = "".join(
                frame["content"] for frame in frames if frame["type"] == "content"
            )
            assert frames[-1]["type"] == "done"
    assert text == mock.text


def sdk_request(
    protocol,
    client,
    *,
    key="gateway-only",
    stream=False,
    model="example",
    unsupported=False,
):
    if protocol == "openai":
        openai = pytest.importorskip("openai")
        with openai.OpenAI(
            base_url="http://testserver/v1",
            api_key=key,
            http_client=client,
            max_retries=0,
        ) as sdk:
            result = sdk.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": "Guide"},
                    {"role": "user", "content": "first"},
                    {"role": "assistant", "content": "reply"},
                    {"role": "user", "content": "last"},
                ],
                max_completion_tokens=8,
                stream=stream,
                extra_body={"unsupported": True} if unsupported else None,
            )
            if stream:
                return "".join(
                    chunk.choices[0].delta.content or ""
                    for chunk in result
                    if chunk.choices
                )
            return result.choices[0].message.content
    if protocol == "anthropic":
        anthropic = pytest.importorskip("anthropic")
        with anthropic.Anthropic(
            base_url="http://testserver", api_key=key, http_client=client, max_retries=0
        ) as sdk:
            options = {
                "model": model,
                "system": "Guide",
                "max_tokens": 8,
                "messages": [
                    {"role": "user", "content": "first"},
                    {"role": "assistant", "content": "reply"},
                    {"role": "user", "content": "last"},
                ],
                "extra_body": {"unsupported": True} if unsupported else None,
            }
            if stream:
                with sdk.messages.stream(**options) as events:
                    return "".join(events.text_stream)
            return "".join(
                block.text for block in sdk.messages.create(**options).content
            )
    genai = pytest.importorskip("google.genai")
    with genai.Client(
        vertexai=False,
        api_key=key,
        http_options=genai.types.HttpOptions(
            base_url="http://testserver",
            api_version="v1beta",
            httpx_client=client,
            retry_options=genai.types.HttpRetryOptions(attempts=1),
        ),
    ) as sdk:
        options = {
            "model": model,
            "contents": [
                genai.types.Content(role=role, parts=[genai.types.Part(text=text)])
                for role, text in [
                    ("user", "first"),
                    ("model", "reply"),
                    ("user", "last"),
                ]
            ],
            "config": genai.types.GenerateContentConfig(
                system_instruction="Guide",
                max_output_tokens=8,
                candidate_count=2 if unsupported else 1,
            ),
        }
        if stream:
            return "".join(
                chunk.text or ""
                for chunk in sdk.models.generate_content_stream(**options)
            )
        return sdk.models.generate_content(**options).text


def sdk_transport(ingress):
    """Use real httpx for SDKs even when Starlette uses httpx2 for TestClient."""

    def dispatch(request):
        response = ingress.request(
            request.method,
            str(request.url),
            headers=dict(request.headers),
            content=request.read(),
        )
        return httpx.Response(
            response.status_code,
            headers=dict(response.headers),
            content=response.content,
        )

    return httpx.Client(transport=httpx.MockTransport(dispatch))


@pytest.mark.parametrize("protocol", PROTOCOLS[:-1])
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("stream", (False, True))
def test_pinned_sdk_matrix(protocol, kind, stream):
    mock = RecordingProvider(width=1)
    if kind == "gemini_native":
        mock.gemini_thought_signature = "opaque-provider-metadata"
    model = "auto" if stream else "example"
    with gateway(mock, provider(kind)) as ingress, sdk_transport(ingress) as client:
        assert sdk_request(protocol, client, model=model, stream=stream) == mock.text
    assert len(mock.calls) == 1


@pytest.mark.parametrize("protocol", PROTOCOLS[:-1])
@pytest.mark.parametrize("stream", (False, True))
@pytest.mark.parametrize(
    "case,status",
    [
        ("authentication", 401),
        ("unsupported", 422),
        ("privacy", 403),
        ("provider", 503),
        ("overload", 503),
        ("timeout", 504),
    ],
)
def test_pinned_sdk_errors(protocol, case, status, stream):
    legacy_sse = (
        stream
        and protocol == "openai"
        and case
        not in (
            "authentication",
            "unsupported",
        )
    )

    entered = Event()
    release = Event()

    class DelayedProvider(RecordingProvider):
        async def handle(self, request):
            entered.set()
            if not await asyncio.to_thread(release.wait, 5):
                raise RuntimeError("Test did not release provider")
            return await super().handle(request)

    mock = DelayedProvider() if case == "overload" else RecordingProvider()
    if case == "provider":
        mock.status = 503
    if case == "timeout":
        mock.delay = 0.2
    kwargs = {"request_timeout_seconds": 0.05} if case == "timeout" else {}
    if case == "overload":
        kwargs.update(max_concurrent_requests=1, max_pending_requests=0)
    if case == "privacy":
        kwargs.update(
            confidential_terms=("Guide",), privacy_rules={"CONFIDENTIAL": "block"}
        )
    sdk_name = {"openai": "openai", "anthropic": "anthropic", "gemini": "google.genai"}[
        protocol
    ]
    sdk = pytest.importorskip(sdk_name)
    error_type = (
        sdk.errors.APIError
        if protocol == "gemini"
        else sdk.APIError
        if legacy_sse
        else sdk.APIStatusError
    )
    with (
        gateway(mock, provider("openai_compatible"), **kwargs) as ingress,
        sdk_transport(ingress) as client,
        ThreadPoolExecutor(max_workers=1) as pool,
    ):
        active = (
            pool.submit(post, ingress, wire("canonical"))
            if case == "overload"
            else None
        )
        try:
            if active is not None:
                assert entered.wait(5)
            with pytest.raises(error_type) as caught:
                sdk_request(
                    protocol,
                    client,
                    key="wrong" if case == "authentication" else "gateway-only",
                    unsupported=case == "unsupported",
                    stream=stream,
                )
        finally:
            release.set()
        if active is not None:
            assert active.result(5).is_success
    error = caught.value
    if legacy_sse:
        assert (
            error.code
            == {
                "privacy": "privacy_rejected",
                "provider": "provider_unavailable",
                "overload": "analysis_overloaded",
                "timeout": "timeout",
            }[case]
        )
    else:
        assert (error.code if protocol == "gemini" else error.status_code) == status
    assert "raw provider credential sentinel" not in str(error)
    assert len(mock.calls) == int(case in ("provider", "timeout", "overload"))


def test_extensions_filter_and_do_not_cross_destination_or_schema():
    mock = RecordingProvider()
    allowed = provider(
        "gemini_native", alias="native", capabilities={"gemini_thinking": True}
    )
    cheaper = provider("openai_compatible", alias="cheap")
    forbidden = provider(
        "gemini_native",
        alias="forbidden",
        destination="not-allowed",
        capabilities={"gemini_thinking": True},
    )
    with gateway(mock, cheaper, allowed, forbidden) as client:
        path, headers, payload = wire("gemini", model="auto")
        payload["generationConfig"]["thinkingConfig"] = {
            "thinkingBudget": 512,
            "includeThoughts": False,
        }
        assert post(client, (path, headers, payload)).is_success
        assert mock.calls[0][1]["generationConfig"]["thinkingConfig"] == {
            "thinkingBudget": 512,
            "includeThoughts": False,
        }
        for alias in ("cheap", "forbidden"):
            assert not post(
                client, (path.replace("/auto:", f"/{alias}:"), headers, payload)
            ).is_success
        payload["generationConfig"]["thinkingConfig"]["note"] = "alice@example.com"
        assert post(client, (path, headers, payload)).status_code == 422
        assert len(mock.calls) == 1
        path, headers, payload = wire("canonical", model="native")
        payload["extensions"] = {"new_protocol": {"note": "alice@example.com"}}
        assert post(client, (path, headers, payload)).status_code == 422
        del payload["extensions"]
        payload["stop"] = ["alice@example.com"]
        assert post(client, (path, headers, payload)).status_code == 403
        assert len(mock.calls) == 1
    with pytest.raises(ValidationError):
        provider("openai_compatible", capabilities={"gemini_thinking": True})


@pytest.mark.parametrize("protocol", PROTOCOLS)
def test_shared_rate_limit_and_protocol_safe_errors(protocol):
    mock = RecordingProvider()
    with gateway(mock, provider("openai_compatible"), requests_per_minute=1) as client:
        assert post(client, wire("canonical")).is_success
        assert post(client, wire(protocol)).status_code == 429
    assert len(mock.calls) == 1


def test_air_null_and_integrity():
    registry = InboundRegistry()
    _, _, body = wire("openai")
    body["temperature"] = None
    original = registry.normalize("openai", body).request
    assert original.explicit_nulls == {"temperature"}
    assert Capability.TEMPERATURE not in original.required_capabilities
    assert Capability.SYSTEM in original.required_capabilities
    assert len(original.messages[0].blocks) == 2

    async def run():
        processor = PrivacyProcessor((PatternDetector(),), MemoryVault())
        context = RequestContext("request", "test")
        policy = combine_rules(
            (Rule(PrivacyAction.ALLOW, frozenset({"allowed"})),), frozenset()
        )
        prepared = await processor.prepare(context, original, policy)
        for delta in (
            {"model": "changed"},
            {"temperature": 1},
            {"stop_sequences": ("changed",)},
            {"top_p": 0.5},
            {"defaulted": frozenset({"max_output_tokens"})},
            {"messages": (Message("user", "changed"),)},
            {"extensions": ProviderExtensions(gemini_thinking_budget=200)},
        ):
            assert not processor.validate(
                replace(prepared, request=replace(original, **delta))
            )
        assert not processor.validate(
            replace(prepared, context=replace(context, application_id="other"))
        )
        assert not processor.validate(
            replace(prepared, allowed_destinations=frozenset({"different"}))
        )
        assert processor.validate(prepared)

    asyncio.run(run())


def test_declarative_mappings():
    engine = MappingEngine(
        {
            "target": {
                "path": "nested.role",
                "type": "string",
                "required": True,
                "handler": "enum",
                "values": {"model": "assistant"},
            },
            "roles": {
                "path": "nested.roles",
                "type": "list",
                "handler": "enum_list",
                "values": {"model": "assistant", "user": "user"},
            },
            "count": {"path": "count", "type": "integer", "default": 1},
        }
    )
    assert engine.extract(
        {"nested": {"role": "model", "roles": ["user", "model"]}}, reject_unknown=True
    ) == {
        "target": "assistant",
        "roles": ["user", "assistant"],
        "count": 1,
    }
    for source in (
        {},
        {"nested": {"role": 1}},
        {"nested": {"role": "model", "ignored": ""}},
    ):
        with pytest.raises(ValueError):
            engine.extract(source, reject_unknown=True)
    for definitions in (
        {
            "one": {"path": "same", "type": "string"},
            "two": {"path": "same.key", "type": "string"},
        },
        {"one": {"path": "data", "type": "string", "handler": "import"}},
        {"one": {"path": "data", "type": "integer", "default": True}},
    ):
        with pytest.raises(ValueError):
            MappingEngine(definitions)


@pytest.mark.parametrize("kind", ("openai_compatible", "anthropic", "gemini_native"))
def test_incomplete_stream_reports_failure_without_retry(kind):
    mock = RecordingProvider(width=1)
    mock.broken_stream = True
    with gateway(
        mock,
        provider(kind),
        provider("openai_compatible", alias="fallback"),
        provider_retries=2,
    ) as client:
        response = post(client, wire("openai", stream=True, model="auto"))
        assert response.status_code == 200
        assert "[DONE]" not in response.text
        assert "stream_interrupted" in response.text
    assert len(mock.calls) == 1


def test_sse_partitions_and_bounded_unterminated_line():
    async def run():
        body = "event: sample\r\ndata: é\r\ndata: ok\r\n\r\n".encode()
        for width in range(1, len(body) + 1):
            response = httpx.Response(200, stream=Fragmented(body, width))
            assert [item async for item in read_events(response)] == [
                ("sample", "é\nok")
            ]
        invalid = httpx.Response(
            200, stream=Fragmented(b"data:" + b"a" * 1_048_576, 1337)
        )
        with pytest.raises(ValueError, match="too large"):
            assert [item async for item in read_events(invalid)] == []

    asyncio.run(run())


@pytest.mark.parametrize(
    "protocol,kind,path,expected",
    (
        ("openai", "openai_compatible", "reasoning_effort", "high"),
        ("anthropic", "anthropic", "cache_control", {"type": "ephemeral"}),
        (
            "gemini",
            "gemini_native",
            "thinkingConfig",
            {"thinkingBudget": 100, "includeThoughts": False},
        ),
    ),
)
def test_native_extension_fidelity(protocol, kind, path, expected):
    feature = {
        "openai": "openai_reasoning",
        "anthropic": "anthropic_cache",
        "gemini": "gemini_thinking",
    }[protocol]
    url, auth, body = wire(protocol, model="auto")
    config = body["generationConfig"] if protocol == "gemini" else body
    config[path] = expected
    mock = RecordingProvider()
    with gateway(mock, provider(kind, capabilities={feature: True})) as client:
        assert post(client, (url, auth, body)).is_success
    payload = mock.calls[0][1]
    forwarded = payload["generationConfig"] if protocol == "gemini" else payload
    assert forwarded[path] == expected
    with gateway(mock, provider(kind)) as client:
        assert post(client, (url, auth, body)).status_code == 422
    assert len(mock.calls) == 1


@pytest.mark.parametrize("protocol", PROTOCOLS)
def test_rejects_uninspected_payloads_and_model_limits(protocol):
    mock = RecordingProvider()
    url, auth, body = wire(protocol)
    with gateway(
        mock, provider("openai_compatible", limits={"max_output_tokens": 4})
    ) as client:
        assert post(client, (url, auth, body)).status_code == 422
        if protocol == "gemini":
            body["contents"][0]["parts"] = [{"inlineData": {"data": "secret"}}]
        elif protocol == "anthropic":
            body["messages"][0]["content"] = [
                {
                    "type": "text",
                    "text": "email@example.com",
                    "cache_control": {"type": "ephemeral"},
                }
            ]
        else:
            body["messages"][0]["content"] = [
                {"type": "image_url", "image_url": "private"}
            ]
        assert post(client, (url, auth, body)).status_code == 422
    assert not mock.calls


@pytest.mark.parametrize("stream", (False, True))
def test_response_placeholders_do_not_cross_native_anthropic_blocks(stream):
    class EchoAcrossBlocks(RecordingProvider):
        def anthropic(self, payload):
            self.text = self.marker = re.search(r"<AEGIS_[0-9a-f]{48}>", str(payload))[
                0
            ]
            return super().anthropic(payload)

    mock = EchoAcrossBlocks(width=1)
    with gateway(
        mock,
        provider("anthropic"),
        privacy_action="tokenize",
    ) as client:
        response = post(client, wire("openai", stream=stream))
    assert response.status_code == 200
    assert "alice@example.com" not in response.text
    if stream:
        frames = [
            json.loads(line[6:])
            for line in response.text.splitlines()
            if line.startswith("data: ") and line != "data: [DONE]"
        ]
        text = "".join(
            choice["delta"].get("content", "")
            for value in frames
            for choice in value.get("choices", [])
        )
    else:
        text = response.json()["choices"][0]["message"]["content"]
    assert text == mock.marker


def test_native_stream_rejects_bad_order_before_commitment():
    mock = RecordingProvider()
    mock.invalid_order = True
    with gateway(mock, provider("anthropic")) as client:
        result = post(client, wire("anthropic", stream=True))
    assert result.status_code == 502
    assert result.json()["error"]["type"] == "api_error"
    assert len(mock.calls) == 1


def test_anthropic_cache_usage_stays_a_subset_for_gateway_accounting():
    class CacheUsage(RecordingProvider):
        def anthropic(self, payload):
            response = super().anthropic(payload)
            body = response.json()
            body["stop_reason"] = "stop_sequence"
            body["stop_sequence"] = "FIN"
            body["usage"].update(
                input_tokens=2, cache_read_input_tokens=6, cache_creation_input_tokens=4
            )
            return httpx.Response(200, json=body)

    mock = CacheUsage()
    with gateway(mock, provider("anthropic")) as client:
        response = post(client, wire("anthropic"))
        auth = {"Authorization": "Bearer gateway-only"}
        metrics = client.get("/metrics", headers=auth).text
    assert response.status_code == 200
    assert response.json()["stop_sequence"] == "FIN"
    assert response.json()["usage"] == {
        "input_tokens": 2,
        "output_tokens": 2,
        "cache_read_input_tokens": 6,
        "cache_creation_input_tokens": 4,
    }
    assert 'aegis_reported_tokens_total{direction="input"} 12\n' in metrics


def test_native_adapters_do_not_coalesce_separately_inspected_system_messages():
    mock = RecordingProvider()
    path, headers, payload = wire("openai", model="auto")
    payload["messages"][:1] = [
        {"role": "system", "content": "alice@"},
        {"role": "system", "content": "example.com"},
    ]
    with gateway(
        mock, provider("anthropic"), provider("gemini_native", alias="native")
    ) as client:
        assert post(client, (path, headers, payload)).status_code == 422
    assert not mock.calls
