"""Presidio recognizers for deterministic rules and configurable dictionaries."""

import asyncio
import re
from concurrent.futures import Executor

from presidio_analyzer import Pattern, PatternRecognizer

from aegis.adapters.text_normalization import TextView, normalize_with_offsets
from aegis.domain.contracts import EntitySpan

__all__ = ("PresidioDetector", "normalize_with_offsets")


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
        view = TextView.normalized(text)
        return view.project(self.scan(view.text))

    def scan(self, text: str) -> tuple[EntitySpan, ...]:
        results = []
        for recognizer in self._recognizers:
            for result in recognizer.analyze(
                text,
                entities=[recognizer.supported_entities[0]],
                regex_flags=re.IGNORECASE,
            ):
                if result.start < result.end:
                    results.append(
                        EntitySpan(
                            result.start,
                            result.end,
                            result.entity_type,
                            result.score,
                        )
                    )
        return tuple(results)
