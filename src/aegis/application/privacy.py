"""Privacy preparation and policy evaluation at the trusted local boundary."""

import hashlib
import hmac
import re
import secrets
from bisect import bisect_right
from collections.abc import Callable
from dataclasses import dataclass, replace
from itertools import accumulate
from time import perf_counter

from aegis.application.analysis_cache import AnalysisCache
from aegis.application.ports import AnalysisOverloaded, Detector, EntityVault
from aegis.application.timing import measure, record
from aegis.domain.contracts import (
    ContentBlock,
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


class PrivacyProcessingError(PrivacyError):
    """Detection or transformation failed, as opposed to a policy denial."""


def _apply_edits(message: Message, edits: list[tuple[int, int, str]]) -> Message:
    if not edits:
        return message
    boundaries = list(accumulate(len(block.text) for block in message.blocks))
    pieces: list[list[str]] = [[] for _ in message.blocks]

    def copy(start: int, end: int) -> None:
        index = bisect_right(boundaries, start)
        while start < end:
            take = min(end, boundaries[index])
            pieces[index].append(message.content[start:take])
            start = take
            index += 1

    cursor = 0
    for start, end, replacement in edits:
        copy(cursor, start)
        pieces[bisect_right(boundaries, start)].append(replacement)
        cursor = end
    copy(cursor, len(message.content))
    return Message(
        message.role, blocks=tuple(ContentBlock("".join(part)) for part in pieces)
    )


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


def _combine_contextual(
    messages: tuple[Message, ...],
    isolated: list[tuple[EntitySpan, ...]],
    groups: tuple[tuple[tuple[int, EntitySpan], ...], ...],
) -> list[tuple[EntitySpan, ...]]:
    if not groups:
        return isolated
    all_spans = [list(spans) for spans in isolated]
    for group in groups:
        for index, span in group:
            all_spans[index].append(span)
    merged = [
        list(merge_spans(msg.content, tuple(spans)))
        for msg, spans in zip(messages, all_spans, strict=True)
    ]

    # Connect touching entity evidence across projected fragments so a stricter
    # category on any fragment is applied to the entire logical entity.
    links: dict[tuple[int, int], set[tuple[int, int]]] = {}
    for group in groups:
        nodes = []
        for index, span in group:
            position = bisect_right(merged[index], span.start, key=lambda s: s.end)
            nodes.append((index, position))
        for node in nodes:
            links.setdefault(node, set()).update(nodes)
    visited: set[tuple[int, int]] = set()
    for node in links:
        if node in visited:
            continue
        component = {node}
        todo = [node]
        while todo:
            pending = links[todo.pop()] - component
            component.update(pending)
            todo.extend(pending)
        visited.update(component)
        categories = frozenset(
            category
            for i, j in component
            for category in merged[i][j].categories | {merged[i][j].entity_type}
        )
        for i, j in component:
            merged[i][j] = replace(merged[i][j], categories=categories)
    return [tuple(spans) for spans in merged]


class PrivacyProcessor:
    def __init__(
        self,
        detectors: tuple[Detector, ...],
        vault: EntityVault,
        *,
        contextual: Callable[
            [tuple[Message, ...]], tuple[tuple[tuple[int, EntitySpan], ...], ...]
        ]
        | None = None,
        detection_cache: AnalysisCache[tuple[EntitySpan, ...]] | None = None,
    ) -> None:
        if not detectors:
            raise ValueError("At least one detector is required")
        self._detectors, self._vault = detectors, vault
        self._contextual = contextual
        self._detection_cache = detection_cache
        self._key = secrets.token_bytes(32)

    def _signature(
        self,
        request: InferenceRequest,
        context: RequestContext,
        fingerprint: str,
        allowed: frozenset[str],
    ) -> bytes:
        data = repr(
            (
                request.version,
                request.model,
                tuple(
                    (message.role, message.blocks, message.content)
                    for message in request.messages
                ),
                request.stream,
                request.max_output_tokens,
                request.temperature,
                request.top_p,
                request.stop_sequences,
                request.extensions,
                tuple(sorted(request.explicit_nulls)),
                tuple(sorted(request.defaulted)),
                request.response_format,
                request.include_stream_usage,
                tuple(sorted(request.required_capabilities)),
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
        started = perf_counter()
        if policy.blocked:
            raise PrivacyError("Request blocked by policy")
        try:
            with measure("privacy_detection_ms"):

                async def detect(text: str, role: str) -> tuple[EntitySpan, ...]:
                    cache = self._detection_cache
                    key = (
                        cache.key(context.application_id, role, text) if cache else b""
                    )
                    if cache is not None and (cached := cache.get(key)) is not None:
                        return cached
                    spans: list[EntitySpan] = []
                    for detector in self._detectors:
                        spans.extend(await detector.detect(text))
                    result = merge_spans(text, tuple(spans))
                    if cache is not None:
                        cache.put(
                            key,
                            result,
                            48
                            + sum(
                                352
                                + 4 * len(span.entity_type)
                                + sum(
                                    96 + 4 * len(category)
                                    for category in span.categories
                                )
                                for span in result
                            ),
                        )
                    return result

                isolated = [
                    await detect(message.content, message.role)
                    for message in request.messages
                ]
                if self._contextual is not None:
                    with measure("contextual_detection_ms"):
                        isolated = _combine_contextual(
                            request.messages,
                            isolated,
                            self._contextual(request.messages),
                        )
                detected_messages = list(zip(request.messages, isolated, strict=True))
                stop_spans = [
                    span
                    for stop in request.stop_sequences
                    for span in await detect(stop, "stop")
                ]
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
                for span in [
                    *stop_spans,
                    *(s for _, spans in detected_messages for s in spans),
                ]
            }
            entity_actions = {
                action for actions in span_actions.values() for action in actions
            }
            if PrivacyAction.BLOCK in entity_actions:
                raise PrivacyError("Request blocked by entity policy")
            if any(
                span_actions[span] & {PrivacyAction.REDACT, PrivacyAction.TOKENIZE}
                for span in stop_spans
            ):
                raise PrivacyError("Stop sequences cannot be safely sanitized")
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
                edits: list[tuple[int, int, str]] = []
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
                    edits.append((span.start, span.end, replacement))
                messages.append(_apply_edits(message, edits))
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
            raise PrivacyProcessingError("Privacy processing failed") from None
        finally:
            record("privacy_preparation_ms", started)

    async def sanitize(
        self,
        context: RequestContext,
        request: InferenceRequest,
        policy: EffectivePolicy,
    ) -> InferenceRequest:
        """Compatibility API; new internal code should pass prepared requests."""
        return (await self.prepare(context, request, policy)).request
