import asyncio
import gzip
from types import SimpleNamespace

import httpx
import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import SecretStr
from test_phase3_protocols import gateway, provider, wire

from aegis.adapters.contextual_detection import ContextualDetector
from aegis.adapters.detection import PatternDetector
from aegis.adapters.http import PerformanceConfig, Settings, create_app
from aegis.adapters.local_models import LocalModelRegistry
from aegis.adapters.response_limits import ResponseLimits
from aegis.adapters.tamarillo import TamarilloClassifier, head_tail
from aegis.adapters.vault import MemoryVault
from aegis.application.analysis_cache import AnalysisCache
from aegis.application.complexity import (
    ClassificationBudget,
    ClassificationInputSelector,
    ThresholdPolicy,
)
from aegis.application.parallel_analysis import ComplexityDistribution
from aegis.application.privacy import (
    PrivacyError,
    PrivacyProcessor,
    Rule,
    combine_rules,
)
from aegis.application.routing import ProviderUnavailable
from aegis.application.threshold_router import ThresholdRouter
from aegis.application.token_estimation import LocalTokenEstimator, OutputTokenEstimator
from aegis.domain.contracts import (
    ContentBlock,
    InferenceRequest,
    Message,
    PrivacyAction,
    RequestContext,
)
from benchmarks.mocks.protocol_provider import Fragmented, RecordingProvider


@pytest.mark.parametrize("values", [(float("nan"), 0, 1), (0, 0, 0.9), (0, 2, -1)])
def test_invalid_distribution(values):
    with pytest.raises(ValueError):
        ComplexityDistribution(*values)


def test_difficulty_and_uncertainty_are_independent():
    value = ComplexityDistribution(0.05, 0.47, 0.48)
    assert value.difficulty_score == pytest.approx(0.285)
    assert value.confidence == 0.48
    assert value.margin == pytest.approx(0.01)
    assert 0 < value.entropy < 1
    assert ComplexityDistribution(1, 0, 0).entropy == 0
    assert ComplexityDistribution(1, 0, 0).difficulty_score == 1
    assert ComplexityDistribution(0, 0, 1).difficulty_score == 0
    policy = ThresholdPolicy(0.25, 0.75)
    assert policy.region(0.25) == "moderate"
    assert policy.region(0.75) == "hard"
    with pytest.raises(ValueError):
        ThresholdPolicy(0.3, 0.3)


@pytest.mark.parametrize(
    "policy,expected",
    [
        ("capable", "expensive"),
        ("efficient", "cheap"),
        ("uncertainty", "expensive"),
        ("switchyard", "cheap"),
    ],
)
def test_moderate_tier_policy(policy, expected):
    class Legacy:
        async def order(self, request, score, efficient, capable):
            assert score == 0.12  # Not the ordinal score.
            return efficient

    request = InferenceRequest("auto", (Message("user", "example"),))
    router = ThresholdRouter(ThresholdPolicy(moderate=policy), Legacy())
    order = asyncio.run(
        router.order_distribution(
            request,
            ComplexityDistribution(0.12, 0.5, 0.38),
            0.12,
            ("cheap",),
            ("expensive",),
        )
    )
    assert order[0] == expected
    assert asyncio.run(
        router.order_distribution(request, None, None, ("cheap",), ("expensive",))
    ) == ("expensive", "cheap")


def test_context_selection_keeps_roles_system_and_dependent_history():
    system = Message("system", "Use only the approved source." * 100)
    previous = Message("user", "3x = 2 and 4y = 9")
    large = Message("assistant", "Background." * 1000)
    standalone = InferenceRequest(
        "auto", (system, previous, large, Message("user", "Define rain."))
    )
    selector = ClassificationInputSelector("latest_user_with_context")
    selected = selector.select(standalone)
    assert selected.omitted and "[system]" in selected.text
    assert "Background" not in selected.text and "3x" not in selected.text
    assert standalone.messages[2] == large
    dependent = InferenceRequest(
        "auto", (system, previous, large, Message("user", "Solve the second equation."))
    )
    assert selector.select(dependent).text.index("[assistant]") < selector.select(
        dependent
    ).text.rindex("[user]")
    assert "3x" in selector.select(dependent).text
    trailing = Message("assistant", "This is not part of the user task." * 500)
    request = InferenceRequest("auto", (*dependent.messages, trailing))
    latest_only = ClassificationInputSelector("latest_user").select(request)
    assert latest_only.text == "[user]\nSolve the second equation."
    assert selector.select(request).text == selector.select(dependent).text
    assert request.messages[-1] == trailing
    assert not selector.select(InferenceRequest("auto", (system,))).omitted
    unicode = InferenceRequest("auto", (previous, Message("user", "समझाइए")))
    assert "3x" in selector.select(unicode).text


@given(budget=st.integers(4, 2048), ratio=st.floats(0.0001, 0.9999))
def test_head_tail_preserves_token_budget_and_specials(budget, ratio):
    ids = list(range(4096))
    selected = head_tail(ids, budget, ratio)
    assert len(selected) == budget
    assert selected[:2] == ids[:2] and selected[-2:] == ids[-2:]
    assert 2048 not in selected


def test_onnx_receives_only_trusted_head_tail_with_matching_attention_mask():
    classifier = object.__new__(TamarilloClassifier)
    classifier._executor = None
    ids = list(range(3000))
    classifier._tokenizer = SimpleNamespace(
        encode=lambda text: SimpleNamespace(ids=ids)
    )
    calls = []

    def run(_outputs, inputs):
        calls.append(inputs)
        return [np.array([[0.0, 1.0, 2.0]])]

    classifier._session = SimpleNamespace(run=run)
    untrusted = ClassificationBudget(truncation="head_tail")
    trusted = ClassificationBudget(truncation="head_tail", trust_truncated=True)
    assert asyncio.run(classifier.classify_bounded("fixture", untrusted)) == (
        None,
        True,
    )
    assert not calls
    prediction, truncated = asyncio.run(classifier.classify_bounded("fixture", trusted))
    assert prediction is not None and truncated
    (inputs,) = calls
    assert inputs["input_ids"].tolist() == [ids[:512] + ids[-1536:]]
    assert inputs["attention_mask"].shape == (1, 2048)
    assert inputs["attention_mask"].dtype == np.int64
    assert np.all(inputs["attention_mask"] == 1)


def test_contextual_fragments_unicode_offsets_new_tokens_and_strict_policy():
    async def run():
        detector = ContextualDetector()
        messages = (
            Message("user", "🦉 mail: ａｌｉｃｅ＠"),
            Message("assistant", "Continue."),
            Message("user", "example.com!"),
        )
        (group,) = detector.detect(messages)
        assert [
            messages[index].content[span.start : span.end] for index, span in group
        ] == ["ａｌｉｃｅ＠", "example.com"]
        assert not detector.detect(
            (Message("user", "Label:"), Message("user", "example.com"))
        )
        assert not detector.detect(
            (Message("user", "alice@"), Message("assistant", "New topic: example.com"))
        )
        cache = AnalysisCache("fixture-v1", 20, 32_000, 60, metric="test")
        processor = PrivacyProcessor(
            (PatternDetector(),),
            MemoryVault(),
            contextual=detector.detect,
            detection_cache=cache,
        )
        request = InferenceRequest("auto", messages)
        destinations = frozenset({"mock"})
        rules = (Rule(PrivacyAction.TOKENIZE, destinations),)
        policy = combine_rules(rules, destinations)
        one = await processor.prepare(RequestContext("one", "app"), request, policy)
        two = await processor.prepare(RequestContext("two", "app"), request, policy)
        assert one.request.messages != two.request.messages
        assert all(
            "example.com" not in x.request.messages[2].content for x in (one, two)
        )
        assert (
            one.request.messages[0].content.split("<AEGIS_")[1]
            != one.request.messages[2].content.split("<AEGIS_")[1]
        )
        with pytest.raises(PrivacyError):
            await processor.prepare(
                RequestContext("three", "app"),
                request,
                combine_rules(rules, destinations, (("EMAIL", PrivacyAction.BLOCK),)),
            )

    asyncio.run(run())


def test_credentials_across_messages_and_contents():
    left = Message("user", blocks=(ContentBlock("key: sk-"), ContentBlock("proj-AbCd")))
    right = Message("user", "0123456789abcdefghijkl")
    spans, *_ = ContextualDetector().detect((left, right))
    assert [span.entity_type for _, span in spans] == ["API_KEY", "API_KEY"]
    assert [
        msg.content[span.start : span.end]
        for msg, (_, span) in zip((left, right), spans)
    ] == [
        "sk-proj-AbCd",
        right.content,
    ]


def test_explicit_continuation_can_start_with_unicode_at_sign():
    messages = (
        Message("user", "Mail demo"),
        Message("assistant", "The rest is: ＠example.test"),
    )
    (group,) = ContextualDetector().detect(messages)
    assert [
        messages[index].content[span.start : span.end] for index, span in group
    ] == ["demo", "＠example.test"]


def test_neutral_acknowledgement_requires_an_explicit_continuation():
    history = (
        Message("user", "The first half of the imaginary email address is mailbox@"),
        Message("assistant", "Noted."),
    )
    assert not ContextualDetector().detect(
        (*history, Message("user", "example.invalid"))
    )
    messages = (
        *history,
        Message("user", "The second half is example.invalid. Join the halves."),
    )
    groups = ContextualDetector().detect(messages)
    assert all(tuple(index for index, _ in group) == (0, 2) for group in groups)
    projected = {
        (index, messages[index].content[span.start : span.end], span.entity_type)
        for group in groups
        for index, span in group
    }
    assert {(0, "mailbox@", "EMAIL"), (2, "example.invalid", "EMAIL")} <= projected


def test_keyed_cache_scope_limits_and_expiration(monkeypatch):
    monkeypatch.setattr("aegis.application.analysis_cache.time.monotonic", lambda: 5.0)
    cache = AnalysisCache("v1", 2, 570, 2, metric="fixture")
    keys = [cache.key("tenant", "role", text) for text in ("first", "second", "third")]
    assert cache.key("other", "role", "first") != keys[0]
    assert cache.key("tenant", "other", "first") != keys[0]
    assert (
        AnalysisCache("v2", 2, 570, 2, metric="fixture").key("tenant", "role", "first")
        != keys[0]
    )
    for index, key in enumerate(keys):
        cache.put(key, index, 16)
    assert cache.get(keys[0]) is None
    assert cache.get(keys[2]) == 2
    cache.put(keys[0], "oversized", 999)
    assert cache.get(keys[0]) is None
    monkeypatch.setattr("aegis.application.analysis_cache.time.monotonic", lambda: 7.0)
    assert cache.get(keys[2]) is None
    cache.clear()
    assert cache.get(keys[1]) is None


def test_cancelled_cache_miss_does_not_corrupt_an_independent_caller():
    async def run():
        entered = asyncio.Queue()
        release = asyncio.Event()
        calls = 0

        class Detector:
            async def detect(self, text):
                nonlocal calls
                calls += 1
                entered.put_nowait(None)
                await release.wait()
                return await PatternDetector().detect(text)

        cache = AnalysisCache("fixture", 32, 32_000, 60, metric="detection")
        processor = PrivacyProcessor(
            (Detector(),), MemoryVault(), detection_cache=cache
        )
        request = InferenceRequest("auto", (Message("user", "sample@example.test"),))
        policy = combine_rules(
            (Rule(PrivacyAction.REDACT, frozenset({"mock"})),), frozenset()
        )
        first = asyncio.create_task(
            processor.prepare(RequestContext("first", "app"), request, policy)
        )
        await entered.get()
        second = asyncio.create_task(
            processor.prepare(RequestContext("second", "app"), request, policy)
        )
        await entered.get()
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
        release.set()
        assert (await second).request.messages[0].content == "[REDACTED]"
        assert (
            await processor.prepare(RequestContext("third", "app"), request, policy)
        ).request.messages[0].content == "[REDACTED]"
        assert calls == 2
        await processor.prepare(RequestContext("fourth", "other-app"), request, policy)
        assert calls == 3

    asyncio.run(run())


def test_token_cost_estimate_is_not_context_admission_or_generation_limit():
    request = InferenceRequest(
        "auto",
        (Message("system", "Answer in French."), Message("user", "Return 3 items: é")),
        max_output_tokens=512,
        stop_sequences=("CONFETTI",),
    )
    estimator = LocalTokenEstimator({"sample": lambda text: len(text.split())})
    basic = estimator.estimate_input(request, "openai_compatible", None)
    compatible = estimator.estimate_input(request, "gemini_native", "sample")
    assert compatible.method == "configured_local_tokenizer" and not compatible.exact
    assert compatible.overhead > basic.overhead
    assert basic.context_tokens > basic.cost_tokens
    assert OutputTokenEstimator().estimate(request, basic.cost_tokens, 512, 512) == 72
    assert request.max_output_tokens == 512


@pytest.mark.parametrize("protocol", ["openai", "anthropic", "gemini", "canonical"])
def test_header_is_universal_strict_and_not_forwarded(protocol):
    path, auth, payload = wire(protocol)
    mock = RecordingProvider()
    with gateway(mock, provider("gemini_native")) as client:
        assert (
            client.post(
                path,
                headers={**auth, "X-Aegis-Sensitivity": "restricted"},
                json=payload,
            ).status_code
            == 403
        )
        assert (
            client.post(
                path,
                headers={**auth, "X-Aegis-Sensitivity": "confidential"},
                json=payload,
            ).status_code
            == 403
        )
        assert (
            client.post(
                path,
                headers=[
                    *auth.items(),
                    ("X-Aegis-Sensitivity", "normal"),
                    ("X-Aegis-Sensitivity", "restricted"),
                ],
                json=payload,
            ).status_code
            == 422
        )
        assert (
            client.post(
                path,
                headers={**auth, "X-Aegis-Sensitivity": "unknown"},
                json=payload,
            ).status_code
            == 422
        )
        assert not mock.calls
        assert (
            client.post(
                path, headers={**auth, "X-Aegis-Sensitivity": "normal"}, json=payload
            ).status_code
            == 200
        )
    assert "x-aegis-sensitivity" not in mock.calls[0][0].headers


@pytest.mark.parametrize("compressed", [False, True])
def test_bounded_provider_response_rejects_before_parsing_and_closes(compressed):
    async def run():
        closed = False

        class Stream(Fragmented):
            async def aclose(self):
                nonlocal closed
                closed = True

        payload = b'{"text":"' + b"x" * 4096 + b'"}'
        wire = gzip.compress(payload) if compressed else payload
        headers = {"content-encoding": "gzip"} if compressed else {}

        def reply(_request):
            return httpx.Response(200, headers=headers, stream=Stream(wire, 4))

        async with httpx.AsyncClient(transport=httpx.MockTransport(reply)) as client:
            with pytest.raises(ProviderUnavailable) as exc:
                await ResponseLimits(buffered=256).post(
                    client, "https://mock.invalid", {}, {}
                )
            assert exc.value.code == "upstream_response_too_large"
            assert not exc.value.retryable
            assert closed

    asyncio.run(run())


def test_ingress_timeout_saturation_and_cancellation_release():
    async def run():
        mock = RecordingProvider()
        app = create_app(
            Settings(
                api_key=SecretStr("gateway-only"),
                routing_strategy="lowest_cost",
                privacy_action="redact",
                allowed_destinations={"allowed"},
                providers=(provider("openai_compatible"),),
                request_read_timeout_seconds=0.2,
                performance=PerformanceConfig(max_ingress_requests=1),
            ),
            LocalModelRegistry({"horizon": lambda _: PatternDetector()}, {}),
            provider_transport=httpx.MockTransport(mock.handle),
        )
        path, auth, payload = wire("openai")
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://gateway"
            ) as client,
        ):
            for cancel in (False, True, True):
                reading = asyncio.Event()

                async def slowly(reading=reading):
                    reading.set()
                    yield b"{"
                    await asyncio.Event().wait()

                running = asyncio.create_task(
                    client.post(path, headers=auth, content=slowly())
                )
                await reading.wait()
                assert (await client.get("/health")).status_code == 200
                assert (
                    await client.post(path, headers=auth, json=payload)
                ).status_code == 503
                if cancel:
                    running.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await running
                else:
                    assert (await running).status_code == 408
                assert not mock.calls
            assert (
                await client.post(path, headers=auth, content=b"{")
            ).status_code == 422
            assert (
                await client.post(path, headers=auth, content=b"x" * 1_000_001)
            ).status_code == 413
            assert (
                await client.post(path, headers=auth, json=payload)
            ).status_code == 200
            assert len(mock.calls) == 1

    asyncio.run(run())


def test_limit_error_after_stream_content_has_no_completion_marker():
    mock = RecordingProvider(width=3)
    mock.text = "ab" + "x" * 2048
    with gateway(
        mock,
        provider("openai_compatible"),
        performance=PerformanceConfig(max_upstream_stream_bytes=250),
    ) as client:
        path, headers, body = wire("openai", True)
        reply = client.post(path, headers=headers, json=body)
        assert reply.status_code == 200
        assert "ab" in reply.text and "stream_interrupted" in reply.text
        assert "[DONE]" not in reply.text


def test_conflicting_body_sensitivity_cannot_be_weakened():
    mock = RecordingProvider()
    with gateway(mock, provider("openai_compatible")) as client:
        path, headers, body = wire("canonical")
        assert (
            client.post(
                path,
                headers={**headers, "x-aegis-sensitivity": "normal"},
                json={**body, "sensitivity": "restricted"},
            ).status_code
            == 403
        )
        assert not mock.calls


@pytest.mark.parametrize(
    "kind", ["openai_compatible", "anthropic", "gemini", "gemini_native"]
)
def test_gateway_bounds_buffered_responses_for_every_adapter_kind(kind):
    mock = RecordingProvider()
    mock.text = "x" * 1024
    with gateway(
        mock,
        provider(kind),
        performance=PerformanceConfig(max_upstream_response_bytes=256),
    ) as client:
        path, headers, body = wire("canonical")
        reply = client.post(path, headers=headers, json=body)
        assert reply.status_code == 502
        assert "xxxxxxxx" not in reply.text
        assert len(mock.calls) == 1


def test_fragmented_mail_entity_block_is_checked_before_outbound():
    mock = RecordingProvider()
    with gateway(
        mock,
        provider("gemini_native"),
        contextual_privacy=True,
        privacy_rules={"EMAIL": "block"},
    ) as client:
        path, headers, body = wire("canonical")
        body["messages"] = [
            {"role": "user", "content": "Contact sample@"},
            {"role": "user", "content": "example.test"},
        ]
        assert client.post(path, headers=headers, json=body).status_code == 403
        assert not mock.calls


@pytest.mark.parametrize(
    ("mode", "expected_model", "expected_calls"),
    [
        ("bypass", "capable-model", 0),
        ("filter", "efficient-model", 0),
        ("classified", "efficient-model", 1),
        ("timeout", "capable-model", 1),
    ],
)
def test_threshold_skip_after_context_filter_and_safe_timeout(
    mode, expected_model, expected_calls
):
    calls = 0

    class Classifier:
        async def classify(self, _text):
            return 0.05

        async def classify_distribution(self, _text):
            nonlocal calls
            calls += 1
            if mode == "timeout":
                await asyncio.Event().wait()
            return ComplexityDistribution(0.05, 0.47, 0.48)

    mock = RecordingProvider()
    config = Settings(
        api_key=SecretStr("gateway-only"),
        routing_strategy="threshold",
        privacy_action="redact",
        allowed_destinations={"allowed", "another"},
        providers=(
            provider("openai_compatible", tier="efficient").model_copy(
                update={"provider_model": "efficient-model"}
            ),
            provider(
                "gemini_native",
                destination="another",
                tier="capable",
                context_window=30 if mode == "filter" else 5000,
            ).model_copy(update={"provider_model": "capable-model"}),
        ),
        complexity={
            "skip_single_tier": True,
            "long_context_bypass": mode == "bypass",
            "long_context_threshold": 1,
            "classifier_timeout_seconds": 0.05,
        },
    )
    app = create_app(
        config,
        LocalModelRegistry(
            {"horizon": lambda _: PatternDetector()},
            {"tamarillo": lambda _: Classifier()},
        ),
        provider_transport=httpx.MockTransport(mock.handle),
    )

    async def run():
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://gateway"
            ) as client,
        ):
            path, auth, body = wire("canonical")
            reply = await client.post(path, headers=auth, json=body)
            assert reply.status_code == 200

    asyncio.run(run())
    destination, payload = mock.calls[0]
    assert (
        expected_model == payload.get("model") or expected_model in destination.url.path
    )
    assert calls == expected_calls
