"""Recognize structured values crossing a plausible nearby message boundary."""

import re
from dataclasses import replace
from typing import NamedTuple

from aegis.adapters.detection import PatternDetector
from aegis.adapters.text_normalization import TextView
from aegis.domain.contracts import EntitySpan, Message

_BOUNDARY = 160
_ACK = re.compile(
    r"(?:continue|go on|and the rest\??|please continue)[.!]?", re.IGNORECASE
)
_NEUTRAL_ACK = re.compile(r"noted[.!]?", re.IGNORECASE)
_CONTINUATION = re.compile(
    r"(?:the rest is|the second (?:half|part) is|continued|continues with)\s*[:=]?\s+",
    re.IGNORECASE,
)
_EMAIL_BOUNDARY = re.compile(r"(?:[\w.+-]+\s*@\s*|[\w.+-]+@[\w.-]+[.-])$")
_KEY_BOUNDARY = re.compile(r"(?:sk-proj-|gh[pousr]_|github_pat_|AKIA)[\w-]*$")
_STRUCTURED_FIELD = re.compile(
    r"\b(?:phone|mobile|telephone|account(?:[ _-]?(?:id|number))?|api[ _-]?key|"
    r"auth[ _-]?token|access[ _-]?token|token|authorization)\s*[:=]",
    re.IGNORECASE,
)
_ACCOUNT = re.compile(
    r"\baccount[ _-]?(?:id|number)\s*[:=]\s*(?P<value>[\w-]{6,40})(?![\w-])",
    re.IGNORECASE,
)


class MessageSpan(NamedTuple):
    message: int
    span: EntitySpan


class ContextualDetector:
    def __init__(self, boundary: int = _BOUNDARY) -> None:
        if not 1 <= boundary <= 320:
            raise ValueError("Invalid contextual detection boundary")
        self._boundary = boundary
        self._detector = PatternDetector()

    def detect(
        self, messages: tuple[Message, ...], *, allow_role_continuation: bool = True
    ) -> tuple[tuple[MessageSpan, ...], ...]:
        groups = []
        for index, message in enumerate(messages[:-1]):
            if message.role != "user":
                continue
            next_index = index + 1
            if messages[next_index].role == "assistant":
                if not allow_role_continuation:
                    continue
                acknowledgement = messages[next_index].content.strip()
                if _ACK.fullmatch(acknowledgement) or (
                    _NEUTRAL_ACK.fullmatch(acknowledgement)
                    and next_index + 1 < len(messages)
                    and messages[next_index + 1].role == "user"
                    and _CONTINUATION.match(messages[next_index + 1].content.lstrip())
                ):
                    next_index += 1
            if next_index >= len(messages) or messages[next_index].role == "system":
                continue
            left = message.content.rstrip()
            right = messages[next_index].content
            start = len(right) - len(right.lstrip())
            # Require an explicit cue before treating assistant output as a continuation.
            indicator = _CONTINUATION.match(right, start)
            if messages[next_index].role == "assistant" and indicator is None:
                continue
            if indicator is not None:
                start = indicator.end()
            left_offset = max(0, len(left) - self._boundary)
            prefix = left[left_offset:]
            suffix = right[start : start + self._boundary]
            if not prefix or not suffix:
                continue
            view = TextView.normalized(prefix + suffix)
            left_normalized = TextView.normalized(prefix).text
            split = len(prefix)
            candidates = self._detector.scan(view.text)
            if indicator is not None:
                candidates += tuple(
                    EntitySpan(*match.span("value"), "ACCOUNT_ID", 1.0)
                    for match in _ACCOUNT.finditer(view.text)
                    if any(char.isdecimal() for char in match["value"])
                )
            for span in view.project(candidates):
                if not span.start < split < span.end:
                    continue
                if span.entity_type == "EMAIL":
                    if not (
                        _EMAIL_BOUNDARY.search(left_normalized)
                        or (
                            indicator is not None
                            and TextView.normalized(suffix).text.startswith("@")
                        )
                    ):
                        continue
                elif span.entity_type in {"PHONE", "ACCOUNT_ID", "IDENTIFIER"}:
                    if not _STRUCTURED_FIELD.search(left_normalized):
                        continue
                elif span.entity_type in {"TOKEN", "API_KEY", "SECRET"}:
                    if not (
                        _KEY_BOUNDARY.search(left_normalized)
                        or (_STRUCTURED_FIELD.search(left_normalized) and indicator)
                    ):
                        continue
                else:
                    continue
                groups.append(
                    (
                        MessageSpan(
                            index,
                            replace(
                                span, start=left_offset + span.start, end=len(left)
                            ),
                        ),
                        MessageSpan(
                            next_index,
                            replace(span, start=start, end=start + span.end - split),
                        ),
                    )
                )
        return tuple(dict.fromkeys(groups))
