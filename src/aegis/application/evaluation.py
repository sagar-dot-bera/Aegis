"""Character-level detection scoring for explicitly annotated offline examples."""

from dataclasses import dataclass

from aegis.domain.contracts import EntitySpan


@dataclass(frozen=True, slots=True)
class DetectionScores:
    true_positive: int
    false_positive: int
    false_negative: int

    @property
    def precision(self) -> float:
        denominator = self.true_positive + self.false_positive
        return self.true_positive / denominator if denominator else 1.0

    @property
    def recall(self) -> float:
        denominator = self.true_positive + self.false_negative
        return self.true_positive / denominator if denominator else 1.0


def score_detection(
    text: str, expected: tuple[EntitySpan, ...], detected: tuple[EntitySpan, ...]
) -> DetectionScores:
    def positions(spans: tuple[EntitySpan, ...]) -> set[int]:
        result: set[int] = set()
        for span in spans:
            if not 0 <= span.start < span.end <= len(text):
                raise ValueError("Invalid evaluation span")
            result.update(range(span.start, span.end))
        return result

    actual = positions(detected)
    gold = positions(expected)
    return DetectionScores(len(actual & gold), len(actual - gold), len(gold - actual))
