"""Phase 1.5 regression fixtures; all sensitive-looking strings are synthetic."""

import asyncio
import threading
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from aegis.adapters.detection import PatternDetector
from aegis.adapters.horizon import HorizonDetector
from aegis.adapters.http import ProviderConfig, Settings, create_app
from aegis.adapters.hybrid_detection import HybridDetector
from aegis.adapters.local_models import LocalModelRegistry
from aegis.adapters.text_normalization import TextView
from aegis.adapters.vault import MemoryVault
from aegis.application.ports import AnalysisOverloaded
from aegis.application.privacy import (
    PrivacyError,
    PrivacyProcessor,
    Rule,
    combine_rules,
)
from aegis.domain.contracts import (
    EntitySpan,
    InferenceRequest,
    Message,
    PrivacyAction,
    RequestContext,
)


@pytest.mark.parametrize(
    ("prefix", "value", "suffix", "kind"),
    [
        ('"api_key": "', "local-fixture-X!:8,", '"}', "API_KEY"),
        (
            "export SERVICE_PASSWORD='",
            "not a production password!#",
            "'\nNEXT=1",
            "PASSWORD",
        ),
        (
            "Authorization: Bearer ",
            "offline-fixture.test.token",
            "\r\nAccept: */*",
            "TOKEN",
        ),
        ("Authorization: Basic ", "RklDVElUSU9VUzo=", "", "TOKEN"),
        ("access_token = ", "offline-fixture-token", " ;retry=0", "TOKEN"),
        (
            'client_secret: """',
            "fixture first line\nfixture second line",
            '"""\n',
            "SECRET",
        ),
        (
            "Team fixture:\n",
            "-----BEGIN PRIVATE KEY-----\nRklDVElUSU9VUw==\n-----END PRIVATE KEY-----",
            "\n",
            "SECRET",
        ),
        ("Dummy value: ", "ghp_" + "X" * 24, " for documentation.", "API_KEY"),
        ("Payment method: ", "５５５５\u20075555\u20115555 4444", ".", "PAYMENT_CARD"),
        ("Contact telephone: ", "+44.(0)20.7946.0010", ".", "PHONE"),
        ("Legal name: '", "sAmByA BaSu", "'.", "PERSON"),
        (
            "Delivery address: ",
            "88 Samplebrook Crescent, Suite 5",
            "; ring at entry",
            "STREET_ADDRESS",
        ),
    ],
)
def test_detects_exact_structured_value(prefix, value, suffix, kind):
    text = prefix + value + suffix
    spans = asyncio.run(PatternDetector().detect(text))
    assert (len(prefix), len(prefix) + len(value), kind) in {
        (span.start, span.end, span.entity_type) for span in spans
    }


@pytest.mark.parametrize(
    "text",
    [
        "Order ID: 12345678901234",
        "Job ID: 0123456789",
        "public hash b3ac88eed3aff328131372a5567320dc8070d855",
        "Log at 2026-12-08 23:22:00: working",
        "Card test checksum is deliberately invalid: 5555 5555 5555 4441",
    ],
)
def test_narrow_rules_do_not_confuse_negative_fixtures(text):
    categories = {
        span.entity_type for span in asyncio.run(PatternDetector().detect(text))
    }
    assert not (
        categories & {"PASSWORD", "SECRET", "TOKEN", "API_KEY", "PAYMENT_CARD", "PHONE"}
    )


def test_normalized_projection_retains_category_evidence_and_offsets():
    async def run():
        raw = "Room ﬃ: contact ｆｉｘｔｕｒｅ\u2060＠example.invalid."
        await_calls = []

        class Contextual:
            async def detect(self, text):
                await_calls.append(text)
                if text == raw:
                    return ()
                start = text.index("fixture")
                return (
                    EntitySpan(
                        start, start + len("fixture@example.invalid"), "SECRET", 0.9
                    ),
                )

        records = await HybridDetector(Contextual()).detect(raw)
        expected = "ｆｉｘｔｕｒｅ\u2060＠example.invalid"
        overlap = {
            span.entity_type
            for span in records
            if raw[span.start : span.end] == expected
        }
        assert {"EMAIL", "SECRET"} <= overlap
        assert await_calls == [raw, TextView.normalized(raw).text]
        await_calls.clear()
        await HybridDetector(Contextual(), normalization=False).detect(raw)
        assert await_calls == [raw]

    asyncio.run(run())


def test_policy_keeps_alias_conflicts_and_broad_secret_restrictions():
    async def run():
        class BroadDetector:
            async def detect(self, text):
                value = "synthetic-k9"
                return (EntitySpan(text.index(value), len(text), "SECRET", 0.9),)

        workflow = PrivacyProcessor((HybridDetector(BroadDetector()),), MemoryVault())
        request = InferenceRequest(
            "mock", (Message("user", "ACCESS_TOKEN=synthetic-k9"),)
        )
        local = frozenset({"local"})
        action = Rule(PrivacyAction.ALLOW, local)
        for other in ("ACCESS_TOKEN", "SECRET"):
            policy = combine_rules(
                (action,),
                local,
                (("TOKEN", PrivacyAction.ALLOW), (other, PrivacyAction.BLOCK)),
            )
            with pytest.raises(PrivacyError):
                await workflow.prepare(
                    RequestContext("test", "fixture"), request, policy
                )

    asyncio.run(run())


def test_does_not_join_independent_messages():
    class UncertainDetector:
        async def detect(self, text):
            return ()

    async def run():
        scanner = PrivacyProcessor(
            (HybridDetector(UncertainDetector()),), MemoryVault()
        )
        messages = (
            Message("user", "Name:"),
            Message("assistant", "Public working group"),
        )
        allowed = frozenset({"local"})
        policy = combine_rules((Rule(PrivacyAction.REDACT, allowed),), allowed)
        request = InferenceRequest("mock", messages)
        assert (
            await scanner.sanitize(RequestContext("r", "a"), request, policy)
        ).messages == messages

    asyncio.run(run())


def test_split_pool_isolates_native_capacity_and_shuts_down():
    executors = {}
    release = threading.Event()
    started = threading.Event()

    class Model:
        async def detect(self, text):
            return ()

        async def classify(self, text):
            return 0.9

    def model(stage):
        def factory(options):
            executors[stage] = options.executor
            return Model()

        return factory

    def occupy():
        started.set()
        release.wait(5)

    config = Settings(
        analysis_workers=2,
        classifier_analysis_workers=1,
        analysis_pending_jobs=0,
        providers=(
            ProviderConfig(
                alias="mock",
                destination="local",
                provider_model="fixture",
                base_url="https://example.invalid/v1",
                api_key=SecretStr("fixture"),
            ),
        ),
    )
    registry = LocalModelRegistry(
        {"horizon": model("privacy")}, {"tamarillo": model("classifier")}
    )
    with TestClient(create_app(config, registry)) as client:
        assert client.get("/ready").status_code == 200
        native = executors["privacy"].submit(occupy)
        try:
            assert started.wait(2)
            with pytest.raises(AnalysisOverloaded):
                executors["privacy"].submit(occupy)
            assert executors["classifier"].submit(lambda: 42).result(2) == 42
        finally:
            release.set()
            native.result(2)
    for executor in executors.values():
        with pytest.raises(RuntimeError, match="shutdown"):
            executor.submit(lambda: None)


def test_vectorized_horizon_decodes_bio_and_rejects_nonfinite_output():
    detector = HorizonDetector.__new__(HorizonDetector)
    detector._labels = {"0": "O", "1": "B-PERSON", "2": "I-PERSON"}
    detector._threshold = 0.5
    encoding = SimpleNamespace(offsets=((0, 0), (0, 4), (5, 9), (10, 16), (0, 0)))
    logits = np.asarray(
        [[0, 3, 0], [0, 3, 0], [0, 0, 3], [3, 0, 0], [3, 0, 0]], dtype=np.float32
    )
    (span,) = detector._decode("Dina Sato tested", encoding, logits)
    assert (span.start, span.end, span.entity_type) == (0, 9, "PERSON")
    assert span.confidence == pytest.approx(np.exp(3) / (np.exp(3) + 2))
    logits[0, 0] = np.nan
    with pytest.raises(ValueError, match="Unexpected model output"):
        detector._decode("Dina Sato tested", encoding, logits)
