"""Build a request-local NFKC view with original code-point ranges."""

import unicodedata
from dataclasses import dataclass, replace

from aegis.domain.contracts import EntitySpan

_INVISIBLE = frozenset("\u200b\u200c\u200d\u2060\ufeff")


def normalize_with_offsets(text: str) -> tuple[str, list[tuple[int, int]]]:
    """Keep line and punctuation boundaries; normalize interacting clusters."""
    chunks: list[str] = []
    offsets: list[tuple[int, int]] = []
    cluster: list[str] = []
    start = end = 0

    def append(value: str) -> None:
        chunks.append(value)
        offsets.extend([(start, end)] * len(value))

    for index, char in enumerate(text):
        if char in _INVISIBLE:
            continue
        if unicodedata.category(char) == "Zs":
            char = " "

        if not cluster:
            start = index
        elif not unicodedata.combining(char):
            # A non-combining input can begin with a combining decomposition,
            # or compose with its predecessor (e.g. adjacent Hangul Jamo).
            prefix = "".join(cluster)
            normalized = unicodedata.normalize("NFKC", prefix)
            if unicodedata.normalize("NFKC", prefix + char) == (
                normalized + unicodedata.normalize("NFKC", char)
            ) and not unicodedata.combining(unicodedata.normalize("NFKD", char)[0]):
                append(normalized)
                cluster.clear()
                start = index
        cluster.append(char)
        end = index + 1
    if cluster:
        append(unicodedata.normalize("NFKC", "".join(cluster)))
    return "".join(chunks), offsets


@dataclass(frozen=True, slots=True)
class TextView:
    text: str
    offsets: list[tuple[int, int]] | None = None

    @classmethod
    def normalized(cls, text: str) -> "TextView":
        if text.isascii():
            return cls(text)
        normalized, offsets = normalize_with_offsets(text)
        return cls(normalized, offsets if normalized != text else None)

    def project(self, spans: tuple[EntitySpan, ...]) -> tuple[EntitySpan, ...]:
        if self.offsets is None:
            return spans
        mapped = []
        for span in spans:
            if not 0 <= span.start < span.end <= len(self.offsets):
                raise ValueError("Invalid normalized detection span")
            mapped.append(
                replace(
                    span,
                    start=self.offsets[span.start][0],
                    end=self.offsets[span.end - 1][1],
                )
            )
        return tuple(mapped)
