"""Request-local composition of rule evidence, Presidio and contextual NER."""

import asyncio
from concurrent.futures import Executor

from aegis.adapters.detection import PatternDetector
from aegis.adapters.presidio_detection import PresidioDetector
from aegis.adapters.text_normalization import TextView
from aegis.application.ports import Detector
from aegis.domain.contracts import EntitySpan


class HybridDetector:
    def __init__(
        self,
        contextual: Detector,
        terms: tuple[str, ...] = (),
        executor: Executor | None = None,
        *,
        normalization: bool = True,
        additional: bool = True,
    ) -> None:
        variants = (
            tuple(TextView.normalized(term).text for term in terms)
            if normalization
            else ()
        )
        configured_terms = tuple(
            dict.fromkeys((*terms, *(term for term in variants if term)))
        )
        self._pattern = PatternDetector(configured_terms, additional=additional)
        self._presidio = PresidioDetector(configured_terms)
        self._contextual = contextual
        self._executor = executor
        self._normalization = normalization

    def _scan(self, text: str) -> tuple[TextView, tuple[EntitySpan, ...]]:
        view = TextView.normalized(text) if self._normalization else TextView(text)
        original = self._pattern.scan(text) + self._presidio.scan(text)
        if view.offsets is None:
            return view, original
        normalized = self._pattern.scan(view.text) + self._presidio.scan(view.text)
        return view, original + view.project(normalized)

    async def detect(self, text: str) -> tuple[EntitySpan, ...]:
        if self._executor is None:
            view, evidence = self._scan(text)
        else:
            view, evidence = await asyncio.get_running_loop().run_in_executor(
                self._executor, self._scan, text
            )
        evidence += await self._contextual.detect(text)
        if view.offsets is not None:
            evidence += view.project(await self._contextual.detect(view.text))
        # Identical spans from multiple representations only need one merge.
        return tuple(dict.fromkeys(evidence))
