"""Conservative deterministic detectors; these do not replace the required NER model."""

import re

from aegis.domain.contracts import EntitySpan


def _valid_card(value: str) -> bool:
    digits = [int(char) for char in value if char.isascii() and char.isdigit()]
    if not 13 <= len(digits) <= 19 or len(set(digits)) == 1:
        return False
    total = 0
    for index, digit in enumerate(reversed(digits)):
        if index % 2:
            digit *= 2
            if digit > 9:
                digit -= 9
        total += digit
    return total % 10 == 0


class PatternDetector:
    def __init__(self, terms: tuple[str, ...] = (), threshold: float = 0.0) -> None:
        if not 0 <= threshold <= 1 or any(not term for term in terms):
            raise ValueError("Invalid detection configuration")
        self._threshold = threshold
        self._patterns = [
            (
                "EMAIL",
                re.compile(r"(?<![\w.+-])[\w.+-]+@[\w-]+(?:\.[\w-]+)+", re.IGNORECASE),
            )
        ]
        self._patterns.extend(
            [
                (
                    "CREDENTIAL",
                    re.compile(
                        r"(?i)\b(?:api[_-]?key|password|token)\s*[:=]\s*[^\s,;]+"
                    ),
                ),
                ("PHONE", re.compile(r"(?<!\w)\+?\d[\d ()-]{7,}\d(?!\w)")),
            ]
        )
        self._patterns.extend(
            ("CONFIDENTIAL", re.compile(re.escape(term), re.IGNORECASE))
            for term in terms
        )

    async def detect(self, text: str) -> tuple[EntitySpan, ...]:
        spans = [
            EntitySpan(match.start(), match.end(), kind, 1.0)
            for kind, pattern in self._patterns
            for match in pattern.finditer(text)
        ]
        for match in re.finditer(r"(?<!\d)(?:\d[ -]?){12,18}\d(?!\d)", text):
            if _valid_card(match.group()):
                spans.append(
                    EntitySpan(match.start(), match.end(), "PAYMENT_CARD", 1.0)
                )
        return tuple(spans)
