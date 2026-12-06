import pytest

from aegis.application.evaluation import score_detection
from aegis.domain.contracts import EntitySpan


def test_character_scoring_handles_overlap_and_over_redaction() -> None:
    expected = (EntitySpan(1, 4, "sensitive", 1.0),)
    detected = (EntitySpan(2, 5, "sensitive", 1.0), EntitySpan(3, 5, "sensitive", 1.0))
    result = score_detection("abcdef", expected, detected)
    assert (result.true_positive, result.false_positive, result.false_negative) == (
        2,
        1,
        1,
    )
    assert result.precision == result.recall == 2 / 3
    with pytest.raises(ValueError):
        score_detection("abc", (EntitySpan(0, 4, "bad", 1.0),), ())
