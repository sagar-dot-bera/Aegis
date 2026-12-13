"""Pinned Horizon token-classification model, executed locally on CPU."""

import asyncio
import hashlib
import json
from concurrent.futures import Executor
from pathlib import Path

import numpy as np
import onnxruntime as ort  # type: ignore[import-untyped]
from tokenizers import Encoding, Tokenizer

from aegis.adapters.onnx_contract import validate_onnx_contract
from aegis.application.timing import measure
from aegis.domain.contracts import EntitySpan

REVISION = "d68e6d89698de9bd91c1dadc49d16479024b7213"
CHECKSUMS = {
    "config.json": "9dcc63e7feee779caf79932f9e400b22aab11dcbd4d173453071a139b2603a62",
    "tokenizer.json": "ac6fc8196d1db9ef82e68f6088e8d77d711b8c6f07589cec7d9d59c4adfc9a1e",
    "model_quantized.onnx": "0866ce86f352b1a1149049e87511aa68b1cb87958a3a4fa5ef5f63536d94ffa0",
}


class HorizonDetector:
    def __init__(
        self,
        directory: Path,
        threshold: float = 0.5,
        executor: Executor | None = None,
        threads: int = 1,
    ) -> None:
        if not 0 <= threshold <= 1:
            raise ValueError("Invalid confidence threshold")
        for name, expected in CHECKSUMS.items():
            with (directory / name).open("rb") as source:
                actual = hashlib.file_digest(source, "sha256").hexdigest()
            if actual != expected:
                raise ValueError(f"Model artifact checksum mismatch: {name}")
        config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
        self._labels: dict[str, str] = config["id2label"]
        if (
            set(self._labels) != {str(i) for i in range(len(self._labels))}
            or self._labels.get("0") != "O"
            or any(
                label != "O" and not label.startswith(("B-", "I-"))
                for label in self._labels.values()
            )
        ):
            raise ValueError("Unsupported detector labels")
        self._tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
        self._tokenizer.enable_truncation(max_length=512, stride=128)
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        self._session = ort.InferenceSession(
            str(directory / "model_quantized.onnx"),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        validate_onnx_contract(self._session, 3, len(self._labels))
        self._threshold = threshold
        self._executor = executor

    async def detect(self, text: str) -> tuple[EntitySpan, ...]:
        return await asyncio.get_running_loop().run_in_executor(
            self._executor, self._detect, text
        )

    def _detect(self, text: str) -> tuple[EntitySpan, ...]:
        encoding = self._tokenizer.encode(text)
        spans: list[EntitySpan] = []
        for window in [encoding, *encoding.overflowing]:
            inputs = {
                "input_ids": np.asarray([window.ids], dtype=np.int64),
                "attention_mask": np.asarray([window.attention_mask], dtype=np.int64),
            }
            with measure("horizon_onnx_ms", count=True):
                logits = self._session.run(None, inputs)[0]
            if logits.shape != (1, len(window.ids), len(self._labels)):
                raise ValueError("Unexpected model output shape")
            spans.extend(self._decode(text, window, logits[0]))
        return tuple(spans)

    def _decode(
        self,
        text: str,
        window: Encoding,
        logits: np.ndarray[tuple[int, int], np.dtype[np.float32]],
    ) -> list[EntitySpan]:
        if not np.isfinite(logits).all():
            raise ValueError("Unexpected model output")
        labels = logits.argmax(axis=1)
        foreground = labels != 0  # Model contract pins label zero to O.
        candidates = logits[foreground]
        confidences = np.zeros(len(labels), dtype=logits.dtype)
        confidences[foreground] = 1 / np.exp(
            candidates - candidates.max(axis=1, keepdims=True)
        ).sum(axis=1)
        spans: list[EntitySpan] = []
        active: EntitySpan | None = None
        for label_id, probability, (start, end) in zip(
            labels, confidences, window.offsets, strict=True
        ):
            if start == end:
                continue
            label = self._labels[str(label_id)]
            confidence = float(probability)
            if label == "O" or confidence < self._threshold:
                if active:
                    spans.append(active)
                    active = None
                continue
            entity_type = label[2:]
            if (
                active
                and label.startswith("I-")
                and entity_type == active.entity_type
                and start >= active.end
                and not text[active.end : start].strip()
            ):
                active = EntitySpan(
                    active.start, end, entity_type, min(active.confidence, confidence)
                )
            else:
                if active:
                    spans.append(active)
                active = EntitySpan(start, end, entity_type, confidence)
        if active:
            spans.append(active)
        return spans
