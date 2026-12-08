import asyncio

import pytest

from aegis.adapters.detection import PatternDetector
from aegis.adapters.vault import MemoryVault
from aegis.application.privacy import (
    PrivacyError,
    PrivacyProcessor,
    Rule,
    authorize_destination,
    combine_rules,
    merge_spans,
    restore_response,
)
from aegis.domain.contracts import (
    EntitySpan,
    InferenceRequest,
    Message,
    PrivacyAction,
    RequestContext,
)


def test_policy_intersects_and_prefers_redaction() -> None:
    policy = combine_rules(
        (
            Rule(PrivacyAction.TOKENIZE, frozenset({"cloud", "local"})),
            Rule(PrivacyAction.LOCAL_ONLY, frozenset({"local", "other"})),
            Rule(PrivacyAction.REDACT, frozenset({"local"})),
        ),
        frozenset({"local"}),
    )
    assert policy.destinations.allowed_destinations == frozenset({"local"})
    assert policy.sanitization == PrivacyAction.REDACT
    assert not policy.blocked
    assert combine_rules((), frozenset()).blocked
    assert combine_rules(
        (Rule(PrivacyAction.BLOCK, frozenset({"local"})),), frozenset({"local"})
    ).blocked


def test_overlap_union_and_invalid_offsets() -> None:
    spans = merge_spans(
        "abcdefgh", (EntitySpan(1, 4, "a", 1), EntitySpan(3, 6, "b", 1))
    )
    assert (spans[0].start, spans[0].end) == (1, 6)
    with pytest.raises(PrivacyError):
        merge_spans("a", (EntitySpan(0, 2, "a", 1),))


def test_tokenization_isolation_and_expiry() -> None:
    async def run() -> None:
        now = [0.0]
        vault = MemoryVault(5, lambda: now[0])
        context = RequestContext("request", "app", "user", "session")
        processor = PrivacyProcessor((PatternDetector(("secret",)),), vault)
        policy = combine_rules(
            (Rule(PrivacyAction.TOKENIZE, frozenset({"local"})),), frozenset({"local"})
        )
        result = await processor.sanitize(
            context, InferenceRequest("m", (Message("user", "secret"),)), policy
        )
        token = result.messages[0].content
        assert token != "secret"
        assert await vault.restore(context, token) == "secret"
        assert (
            await vault.restore(
                RequestContext("other", "app", "user", "session"), token
            )
            is None
        )
        assert (
            await vault.restore(
                RequestContext("request", "other", "user", "session"), token
            )
            is None
        )
        now[0] = 5
        assert await vault.restore(context, token) is None

    asyncio.run(run())


def test_authorization_and_response_isolation() -> None:
    async def run() -> None:
        vault = MemoryVault()
        owner = RequestContext("r", "a", "u", "s")
        other = RequestContext("r2", "a", "u", "s")
        token = await vault.store(owner, "secret")
        assert await restore_response(owner, f"x {token}", vault) == "x secret"
        assert await restore_response(other, token, vault) == token
        policy = combine_rules(
            (Rule(PrivacyAction.LOCAL_ONLY, frozenset({"local", "cloud"})),),
            frozenset({"local"}),
        )
        authorize_destination(policy, "local")
        with pytest.raises(PrivacyError):
            authorize_destination(policy, "cloud")

    asyncio.run(run())


def test_privacy_errors_do_not_chain_sensitive_exception() -> None:
    class Broken:
        async def detect(self, text: str) -> tuple[EntitySpan, ...]:
            raise RuntimeError(text)

    async def run() -> None:
        processor = PrivacyProcessor((Broken(),), MemoryVault())
        policy = combine_rules(
            (Rule(PrivacyAction.ALLOW, frozenset({"local"})),), frozenset({"local"})
        )
        with pytest.raises(PrivacyError) as raised:
            await processor.sanitize(
                RequestContext("r", "a"),
                InferenceRequest("m", (Message("user", "secret"),)),
                policy,
            )
        assert raised.value.__suppress_context__

    asyncio.run(run())


def test_entity_rules_block_and_limit_destinations() -> None:
    class Detector:
        async def detect(self, text: str) -> tuple[EntitySpan, ...]:
            return (
                EntitySpan(0, 5, "PERSON", 1),
                EntitySpan(6, len(text), "PASSWORD", 1),
            )

    async def run() -> None:
        processor = PrivacyProcessor((Detector(),), MemoryVault())
        policy = combine_rules(
            (Rule(PrivacyAction.ALLOW, frozenset({"cloud", "local"})),),
            frozenset({"local"}),
            (("PERSON", PrivacyAction.TOKENIZE), ("PASSWORD", PrivacyAction.BLOCK)),
        )
        with pytest.raises(PrivacyError, match="entity policy"):
            await processor.prepare(
                RequestContext("r", "app"),
                InferenceRequest("m", (Message("user", "alice secret"),)),
                policy,
            )

    asyncio.run(run())


def test_detector_failure_fails_closed() -> None:
    class Broken:
        async def detect(self, text: str) -> tuple[EntitySpan, ...]:
            raise RuntimeError("sensitive error")

    async def run() -> None:
        processor = PrivacyProcessor((Broken(),), MemoryVault())
        policy = combine_rules(
            (Rule(PrivacyAction.ALLOW, frozenset({"local"})),), frozenset({"local"})
        )
        with pytest.raises(PrivacyError, match="Privacy processing failed"):
            await processor.sanitize(
                RequestContext("r", "a"),
                InferenceRequest("m", (Message("user", "secret"),)),
                policy,
            )

    asyncio.run(run())


def test_vault_reuses_and_clears_only_request_tokens() -> None:
    async def run() -> None:
        vault = MemoryVault()
        first = RequestContext("one", "app")
        second = RequestContext("two", "app")
        token = await vault.store(first, "value")
        assert await vault.store(first, "value") == token
        other = await vault.store(second, "value")
        assert other != token
        await vault.clear(first)
        assert await vault.restore(first, token) is None
        assert await vault.restore(second, other) == "value"

    asyncio.run(run())


def test_unconfigured_entity_default_and_overlapping_rules() -> None:
    class Detector:
        async def detect(self, text: str) -> tuple[EntitySpan, ...]:
            return (EntitySpan(0, 5, "PERSON", 1), EntitySpan(3, 8, "SECRET", 1))

    async def run() -> None:
        vault = MemoryVault()
        processor = PrivacyProcessor((Detector(),), vault)
        context = RequestContext("r", "app")
        request = InferenceRequest("m", (Message("user", "abcdefgh"),))
        base = (Rule(PrivacyAction.ALLOW, frozenset({"cloud", "local"})),)
        policy = combine_rules(
            base,
            frozenset({"local"}),
            (("PERSON", PrivacyAction.TOKENIZE), ("SECRET", PrivacyAction.REDACT)),
            PrivacyAction.BLOCK,
        )
        prepared = await processor.prepare(context, request, policy)
        assert prepared.request.messages[0].content == "[REDACTED]"
        blocked = combine_rules(
            base,
            frozenset({"local"}),
            (("PERSON", PrivacyAction.TOKENIZE),),
            PrivacyAction.BLOCK,
        )
        with pytest.raises(PrivacyError):
            await processor.prepare(context, request, blocked)
        local = combine_rules(base, frozenset({"local"}), (), PrivacyAction.LOCAL_ONLY)
        assert (
            await processor.prepare(context, request, local)
        ).allowed_destinations == frozenset({"local"})

    asyncio.run(run())


def test_structured_credentials_are_detected() -> None:
    async def run() -> None:
        text = '{"password": "secret-value", "api_key": "key-value"}'
        spans = await PatternDetector().detect(text)
        assert any(
            span.entity_type == "PASSWORD"
            and "secret-value" in text[span.start : span.end]
            for span in spans
        )
        assert any(
            span.entity_type == "API_KEY" and "key-value" in text[span.start : span.end]
            for span in spans
        )

    asyncio.run(run())


def test_primary_category_is_not_lost_when_evidence_categories_exist() -> None:
    class Detector:
        async def detect(self, text: str) -> tuple[EntitySpan, ...]:
            return (EntitySpan(0, len(text), "PASSWORD", 1, frozenset({"PERSON"})),)

    async def run() -> None:
        processor = PrivacyProcessor((Detector(),), MemoryVault())
        policy = combine_rules(
            (Rule(PrivacyAction.ALLOW, frozenset({"cloud"})),),
            frozenset(),
            (("PASSWORD", PrivacyAction.BLOCK), ("PERSON", PrivacyAction.TOKENIZE)),
        )
        with pytest.raises(PrivacyError, match="entity policy"):
            await processor.prepare(
                RequestContext("r", "app"),
                InferenceRequest("m", (Message("user", "secret"),)),
                policy,
            )

    asyncio.run(run())
