"""Privacy preparation and policy evaluation at the trusted local boundary."""

import hashlib
import hmac
import re
import secrets
from dataclasses import dataclass, replace
from time import perf_counter

from aegis.application.ports import AnalysisOverloaded, Detector, EntityVault
from aegis.application.timing import measure, record
from aegis.domain.contracts import (
    DestinationConstraints,
    EntitySpan,
    InferenceRequest,
    Message,
    PreparedInferenceRequest,
    PrivacyAction,
    RequestContext,
)


class PrivacyError(Exception):
    """A request could not be processed safely."""


_PLACEHOLDER = re.compile(r"<AEGIS_[0-9a-f]{48}>")


async def restore_response(
    context: RequestContext, text: str, vault: EntityVault
) -> str:
    try:
        parts: list[str] = []
        start = 0
        for match in _PLACEHOLDER.finditer(text):
            parts.append(text[start : match.start()])
            value = await vault.restore(context, match.group())
            parts.append(value if value is not None else match.group())
            start = match.end()
        parts.append(text[start:])
        return "".join(parts)
    except Exception:  # noqa: BLE001 - adapter exceptions may include sensitive input
        raise PrivacyError("Response reconstruction failed") from None


@dataclass(frozen=True, slots=True)
class Rule:
    action: PrivacyAction
    destinations: frozenset[str]


@dataclass(frozen=True, slots=True)
class EffectivePolicy:
    destinations: DestinationConstraints
    sanitization: PrivacyAction
    blocked: bool
    private_destinations: frozenset[str] = frozenset()
    entity_rules: tuple[tuple[str, PrivacyAction], ...] = ()
    default_entity_action: PrivacyAction = PrivacyAction.ALLOW


def combine_rules(
    rules: tuple[Rule, ...],
    private: frozenset[str],
    entity_rules: tuple[tuple[str, PrivacyAction], ...] = (),
    default_entity_action: PrivacyAction = PrivacyAction.ALLOW,
) -> EffectivePolicy:
    """Resolve global policy; entity restrictions are applied after detection."""
    if not rules:
        return EffectivePolicy(
            DestinationConstraints(frozenset()),
            PrivacyAction.ALLOW,
            True,
            private,
            entity_rules,
            default_entity_action,
        )
    allowed = rules[0].destinations
    for rule in rules[1:]:
        allowed &= rule.destinations
    actions = {rule.action for rule in rules}
    if PrivacyAction.LOCAL_ONLY in actions:
        allowed &= private
    sanitization = (
        PrivacyAction.REDACT
        if PrivacyAction.REDACT in actions
        else PrivacyAction.TOKENIZE
        if PrivacyAction.TOKENIZE in actions
        else PrivacyAction.ALLOW
    )
    return EffectivePolicy(
        DestinationConstraints(allowed),
        sanitization,
        PrivacyAction.BLOCK in actions or not allowed,
        private,
        entity_rules,
        default_entity_action,
    )


def policy_fingerprint(policy: EffectivePolicy) -> str:
    value = repr(
        (
            policy.destinations.allowed_destinations,
            policy.sanitization,
            policy.blocked,
            policy.private_destinations,
            policy.entity_rules,
            policy.default_entity_action,
        )
    )
    return hashlib.sha256(value.encode()).hexdigest()


def authorize_destination(policy: EffectivePolicy, destination: str) -> None:
    if policy.blocked or destination not in policy.destinations.allowed_destinations:
        raise PrivacyError("Destination is not authorized")


def merge_spans(text: str, spans: tuple[EntitySpan, ...]) -> tuple[EntitySpan, ...]:
    """Merge overlaps without discarding detector/category evidence."""
    for span in spans:
        if not (0 <= span.start < span.end <= len(text) and 0 <= span.confidence <= 1):
            raise PrivacyError("Invalid detection span")
    merged: list[EntitySpan] = []
    for span in sorted(spans, key=lambda value: (value.start, value.end)):
        if merged and span.start < merged[-1].end:
            previous = merged[-1]
            merged[-1] = EntitySpan(
                previous.start,
                max(previous.end, span.end),
                previous.entity_type,
                max(previous.confidence, span.confidence),
                previous.categories
                | span.categories
                | frozenset((previous.entity_type, span.entity_type)),
            )
        else:
            merged.append(span)
    return tuple(merged)


class PrivacyProcessor:
    def __init__(self, detectors: tuple[Detector, ...], vault: EntityVault) -> None:
        if not detectors:
            raise ValueError("At least one detector is required")
        self._detectors, self._vault = detectors, vault
        self._key = secrets.token_bytes(32)

    def _signature(
        self,
        request: InferenceRequest,
        context: RequestContext,
        fingerprint: str,
        allowed: frozenset[str],
    ) -> bytes:
        # The provider model may be selected later; messages and stream mode cannot.
        data = repr(
            (
                request.messages,
                request.stream,
                request.max_output_tokens,
                request.temperature,
                context,
                fingerprint,
                tuple(sorted(allowed)),
            )
        )
        return hmac.digest(self._key, data.encode(), "sha256")

    def validate(self, prepared: PreparedInferenceRequest) -> bool:
        return hmac.compare_digest(
            prepared.signature,
            self._signature(
                prepared.request,
                prepared.context,
                prepared.policy_fingerprint,
                prepared.allowed_destinations,
            ),
        )

    @staticmethod
    def _canonical(category: str) -> str:
        category = category.upper().replace("-", "_").replace(" ", "_")
        return {
            "EMAIL_ADDRESS": "EMAIL",
            "PHONE_NUMBER": "PHONE",
            "CREDIT_CARD": "PAYMENT_CARD",
            "NAME": "PERSON",
            "ACCESS_TOKEN": "TOKEN",
            "REFRESH_TOKEN": "TOKEN",
        }.get(category, category)

    async def prepare(
        self,
        context: RequestContext,
        request: InferenceRequest,
        policy: EffectivePolicy,
    ) -> PreparedInferenceRequest:
        if policy.blocked:
            raise PrivacyError("Request blocked by policy")
        try:
            detected_messages: list[tuple[Message, tuple[EntitySpan, ...]]] = []
            with measure("privacy_detection_ms"):
                for message in request.messages:
                    spans: list[EntitySpan] = []
                    for detector in self._detectors:
                        spans.extend(await detector.detect(message.content))
                    detected_messages.append(
                        (message, merge_spans(message.content, tuple(spans)))
                    )
            configured: dict[str, set[PrivacyAction]] = {}
            policy_started = perf_counter()
            for category, action in policy.entity_rules:
                configured.setdefault(self._canonical(category), set()).add(action)
            fallback = {policy.default_entity_action}
            span_actions = {
                span: {policy.sanitization}.union(
                    *(
                        configured.get(self._canonical(category), fallback)
                        for category in span.categories | {span.entity_type}
                    )
                )
                for _, spans in detected_messages
                for span in spans
            }
            entity_actions = {
                action for actions in span_actions.values() for action in actions
            }
            if PrivacyAction.BLOCK in entity_actions:
                raise PrivacyError("Request blocked by entity policy")
            allowed = policy.destinations.allowed_destinations
            if PrivacyAction.LOCAL_ONLY in entity_actions:
                allowed &= policy.private_destinations
            if not allowed:
                raise PrivacyError("No destination is authorized by entity policy")
            record("policy_evaluation_ms", policy_started)
            sanitization_started = perf_counter()
            messages: list[Message] = []
            for message, detected_spans in detected_messages:
                text = message.content
                if not detected_spans:
                    messages.append(message)
                    continue
                pieces: list[str] = []
                cursor = 0
                for span in detected_spans:
                    actions = span_actions[span]
                    action = (
                        PrivacyAction.REDACT
                        if PrivacyAction.REDACT in actions
                        else PrivacyAction.TOKENIZE
                        if PrivacyAction.TOKENIZE in actions
                        else PrivacyAction.ALLOW
                    )
                    if action == PrivacyAction.REDACT:
                        replacement = "[REDACTED]"
                    elif action == PrivacyAction.TOKENIZE:
                        replacement = await self._vault.store(
                            context, text[span.start : span.end]
                        )
                    else:
                        continue
                    pieces.extend((text[cursor : span.start], replacement))
                    cursor = span.end
                pieces.append(text[cursor:])
                messages.append(Message(message.role, "".join(pieces)))
            sanitized = replace(request, messages=tuple(messages))
            fingerprint = policy_fingerprint(policy)
            record("sanitization_ms", sanitization_started)
            return PreparedInferenceRequest(
                sanitized,
                context,
                fingerprint,
                allowed,
                self._signature(sanitized, context, fingerprint, allowed),
            )
        except (PrivacyError, AnalysisOverloaded):
            raise
        except Exception:  # noqa: BLE001 - adapter exceptions may include sensitive input
            raise PrivacyError("Privacy processing failed") from None

    async def sanitize(
        self,
        context: RequestContext,
        request: InferenceRequest,
        policy: EffectivePolicy,
    ) -> InferenceRequest:
        """Compatibility API; new internal code should pass prepared requests."""
        return (await self.prepare(context, request, policy)).request
