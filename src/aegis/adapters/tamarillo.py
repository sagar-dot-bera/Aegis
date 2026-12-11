"""Pinned local English prompt complexity classifier."""

import asyncio
import hashlib
import json
from concurrent.futures import Executor
from pathlib import Path

import numpy as np
import onnxruntime as ort  # type: ignore[import-untyped]
from tokenizers import Tokenizer

from aegis.adapters.onnx_contract import validate_onnx_contract
from aegis.application.parallel_analysis import ComplexityDistribution
from aegis.application.timing import measure

REVISION = "1a6c1f8b5bafee6516dff9408c8616291c91deb5"
CHECKSUMS = {
    "config.json": "67ef0834c3089c9d0ecbc3a3108c524a095ee83c9d593f7cd8d4cbf4a62b0af2",
    "tokenizer.json": "6c8aaa9a542084f2457eab775d4eeb51f92a70c0fd9de28d5edb0ddec3c08d30",
    "model_quantized.onnx": "a3147a6cd8f15b25944d5bf7de7006708205bd51208e0961e38cb02e1e08a3f8",
}


class TamarilloClassifier:
    def __init__(
        self, directory: Path, executor: Executor | None = None, threads: int = 1
    ) -> None:
        for name, checksum in CHECKSUMS.items():
            with (directory / name).open("rb") as source:
                if hashlib.file_digest(source, "sha256").hexdigest() != checksum:
                    raise ValueError(f"Model artifact checksum mismatch: {name}")
        config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
        if config.get("id2label") != {
            "0": "STRONG_MODEL_NEEDED",
            "1": "MODERATE_TIE",
            "2": "WEAK_MODEL_SUFFICIENT",
        }:
            raise ValueError("Unsupported classifier labels")
        self._tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
        self._tokenizer.enable_truncation(max_length=2048)
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        self._session = ort.InferenceSession(
            str(directory / "model_quantized.onnx"),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        validate_onnx_contract(self._session, 2, 3)
        self._executor = executor

    async def classify(self, text: str) -> float:
        return (await self.classify_distribution(text)).strong

    async def classify_distribution(self, text: str) -> ComplexityDistribution:
        return await asyncio.get_running_loop().run_in_executor(
            self._executor, self._classify, text
        )

    def _classify(self, text: str) -> ComplexityDistribution:
        encoding = self._tokenizer.encode(text)
        if encoding.overflowing:
            # An incomplete classification must not be treated as a reliable verdict.
            raise ValueError("Classifier input exceeds its context limit")
        inputs = {
            "input_ids": np.asarray([encoding.ids], dtype=np.int64),
            "attention_mask": np.asarray([encoding.attention_mask], dtype=np.int64),
        }
        with measure("tamarillo_onnx_ms"):
            logits = self._session.run(None, inputs)[0][0]
        if logits.shape != (3,) or not np.isfinite(logits).all():
            raise ValueError("Invalid classifier output")
        weights = np.exp(logits - np.max(logits))
        probabilities = weights / weights.sum()
        return ComplexityDistribution(*(float(value) for value in probabilities))
