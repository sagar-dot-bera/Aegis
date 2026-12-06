"""Presidio recognizers for deterministic rules and configurable dictionaries."""

import re
import unicodedata

from presidio_analyzer import Pattern, PatternRecognizer

from aegis.domain.contracts import EntitySpan


class PresidioDetector:
    def __init__(self, terms: tuple[str, ...] = ()) -> None:
        if any(not term for term in terms):
            raise ValueError("Empty confidential term")
        self._recognizers = [
            PatternRecognizer(
                supported_entity="EMAIL",
                patterns=[
                    Pattern("email", r"(?<![\w.+-])[\w.+-]+@[\w-]+(?:\.[\w-]+)+", 1.0)
                ],
            )
        ]
        if terms:
            self._recognizers.append(
                PatternRecognizer(
                    supported_entity="CONFIDENTIAL", deny_list=list(terms)
                )
            )

    async def detect(self, text: str) -> tuple[EntitySpan, ...]:
        # Character-wise normalization preserves a reversible index map, including expansions.
        chunks = [unicodedata.normalize("NFKC", char) for char in text]
        normalized = "".join(chunks)
        offsets = [i for i, chunk in enumerate(chunks) for _ in chunk]
        results = []
        for recognizer in self._recognizers:
            for result in recognizer.analyze(
                normalized,
                entities=[recognizer.supported_entities[0]],
                regex_flags=re.IGNORECASE,
            ):
                if result.start < result.end:
                    results.append(
                        EntitySpan(
                            offsets[result.start],
                            offsets[result.end - 1] + 1,
                            result.entity_type,
                            result.score,
                        )
                    )
        return tuple(results)
