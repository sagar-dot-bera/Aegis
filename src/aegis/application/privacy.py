"""Privacy primitives; callers must supply every required detector and policy."""

import re
from dataclasses import dataclass

from aegis.application.ports import Detector, EntityVault
from aegis.domain.contracts import (
    DestinationConstraints,
    EntitySpan,
    InferenceRequest,
    Message,
    PrivacyAction,
    RequestContext,
)


class PrivacyError(Exception):
    """A request could not be processed safely."""


_PLACEHOLDER = re.compile(r"<AEGIS_[0-9a-f]{48}>")


async def restore_response(
    context: RequestContext, text: str, vault: EntityVault
) -> str:
    """Restore only tokens belonging to the current context; leave unknown tokens intact."""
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
    except Exception:  # noqa: BLE001 - fail closed on any adapter failure
        raise PrivacyError("Response reconstruction failed") from None


def authorize_destination(policy: "EffectivePolicy", destination: str) -> None:
    if policy.blocked or destination not in policy.destinations.allowed_destinations:
        raise PrivacyError("Destination is not authorized")


@dataclass(frozen=True, slots=True)
class Rule:
    action: PrivacyAction
    destinations: frozenset[str]


@dataclass(frozen=True, slots=True)
class EffectivePolicy:
    destinations: DestinationConstraints
    sanitization: PrivacyAction
    blocked: bool


def combine_rules(rules: tuple[Rule, ...], private: frozenset[str]) -> EffectivePolicy:
    """Intersect destination permissions and choose the strongest sanitization."""
    if not rules:
        return EffectivePolicy(
            DestinationConstraints(frozenset()), PrivacyAction.ALLOW, True
        )
    allowed = rules[0].destinations
    for rule in rules[1:]:
        allowed = allowed & rule.destinations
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
    )


def merge_spans(text: str, spans: tuple[EntitySpan, ...]) -> tuple[EntitySpan, ...]:
    """Merge overlaps into their full union to avoid exposing partial entities."""
    for span in spans:
        if not (0 <= span.start < span.end <= len(text) and 0 <= span.confidence <= 1):
            raise PrivacyError("Invalid detection span")
    ordered = sorted(spans, key=lambda span: (span.start, span.end))
    merged: list[EntitySpan] = []
    for span in ordered:
        if merged and span.start < merged[-1].end:
            previous = merged[-1]
            merged[-1] = EntitySpan(
                previous.start,
                max(previous.end, span.end),
                "OVERLAP",
                max(previous.confidence, span.confidence),
            )
        else:
            merged.append(span)
    return tuple(merged)


class PrivacyProcessor:
    def __init__(self, detectors: tuple[Detector, ...], vault: EntityVault) -> None:
        if not detectors:
            raise ValueError("At least one detector is required")
        self._detectors = detectors
        self._vault = vault

    async def sanitize(
        self,
        context: RequestContext,
        request: InferenceRequest,
        policy: EffectivePolicy,
    ) -> InferenceRequest:
        if policy.blocked:
            raise PrivacyError("Request blocked by policy")
        try:
            messages = []
            for message in request.messages:
                spans: list[EntitySpan] = []
                for detector in self._detectors:
                    spans.extend(await detector.detect(message.content))
                detected = merge_spans(message.content, tuple(spans))
                text = message.content
                if policy.sanitization in (
                    PrivacyAction.REDACT,
                    PrivacyAction.TOKENIZE,
                ):
                    for span in reversed(detected):
                        replacement = "[REDACTED]"
                        if policy.sanitization == PrivacyAction.TOKENIZE:
                            replacement = await self._vault.store(
                                context, text[span.start : span.end]
                            )
                        text = text[: span.start] + replacement + text[span.end :]
                messages.append(Message(message.role, text))
            return InferenceRequest(request.model, tuple(messages), request.stream)
        except Exception:  # noqa: BLE001 - fail closed on any adapter failure
            # Third-party exceptions can contain input text or credentials.
            raise PrivacyError("Privacy processing failed") from None
