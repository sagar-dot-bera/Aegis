"""Presidio recognizers for deterministic rules and configurable dictionaries."""

import asyncio
import re
import unicodedata
from concurrent.futures import Executor

from presidio_analyzer import Pattern, PatternRecognizer

from aegis.domain.contracts import EntitySpan


def normalize_with_offsets(text: str) -> tuple[str, list[tuple[int, int]]]:
    """Normalize interacting character clusters and retain original spans."""
    clusters: list[tuple[str, int, int]] = []
    for index, char in enumerate(text):
        if char in "\u200b\u200c\u200d\ufeff":
            continue
        if clusters:
            previous, start, _ = clusters[-1]
            interacts = unicodedata.combining(char) != 0 or (
                unicodedata.normalize("NFKC", previous + char)
                != unicodedata.normalize("NFKC", previous)
                + unicodedata.normalize("NFKC", char)
            )
            if interacts:
                clusters[-1] = (previous + char, start, index + 1)
                continue
        clusters.append((char, index, index + 1))
    normalized = []
    offsets: list[tuple[int, int]] = []
    for cluster, start, end in clusters:
        value = unicodedata.normalize("NFKC", cluster)
        normalized.append(value)
        offsets.extend([(start, end)] * len(value))
    return "".join(normalized), offsets


class PresidioDetector:
    def __init__(
        self, terms: tuple[str, ...] = (), executor: Executor | None = None
    ) -> None:
        if any(not term for term in terms):
            raise ValueError("Empty confidential term")
        self._executor = executor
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
        if self._executor is not None:
            return await asyncio.get_running_loop().run_in_executor(
                self._executor, self._detect, text
            )
        return self._detect(text)

    def _detect(self, text: str) -> tuple[EntitySpan, ...]:
        normalized, offsets = normalize_with_offsets(text)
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
                            offsets[result.start][0],
                            offsets[result.end - 1][1],
                            result.entity_type,
                            result.score,
                        )
                    )
        return tuple(results)
