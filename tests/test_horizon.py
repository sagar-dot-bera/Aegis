import asyncio
from pathlib import Path

import pytest

from aegis.adapters.horizon import CHECKSUMS, HorizonDetector


def test_rejects_missing_or_corrupt_artifacts(tmp_path: Path) -> None:
    for name in CHECKSUMS:
        (tmp_path / name).write_bytes(b"invalid")
    with pytest.raises(ValueError, match="checksum mismatch"):
        HorizonDetector(tmp_path)


@pytest.mark.skipif(
    not Path("models/horizon/model_quantized.onnx").exists(),
    reason="model artifacts are optional in CI",
)
def test_local_model_detects_email_beyond_first_window() -> None:
    detector = HorizonDetector(Path("models/horizon"))
    text = "hello world " * 600 + " Contact alice@example.com."
    spans = asyncio.run(detector.detect(text))
    position = text.index("alice@example.com")
    assert any(
        span.entity_type == "EMAIL" and span.start <= position < span.end
        for span in spans
    )
