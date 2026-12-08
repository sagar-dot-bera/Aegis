"""Score local detection against a JSON file of annotated text and character spans."""

import argparse
import asyncio
import json
import sys
from pathlib import Path

from aegis.adapters.detection import PatternDetector
from aegis.adapters.horizon import HorizonDetector
from aegis.adapters.presidio_detection import PresidioDetector
from aegis.application.evaluation import score_detection
from aegis.domain.contracts import EntitySpan


async def evaluate(path: Path, model_dir: Path) -> None:
    examples = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(examples, list) or not examples:
        raise ValueError("Dataset must be a nonempty JSON array")
    detectors = (PatternDetector(), PresidioDetector(), HorizonDetector(model_dir))
    true_positive = false_positive = false_negative = 0
    for example in examples:
        text = example["text"]
        expected = tuple(
            EntitySpan(span[0], span[1], "GOLD", 1.0) for span in example["spans"]
        )
        detected: list[EntitySpan] = []
        for detector in detectors:
            detected.extend(await detector.detect(text))
        result = score_detection(text, expected, tuple(detected))
        true_positive += result.true_positive
        false_positive += result.false_positive
        false_negative += result.false_negative
    precision = (
        true_positive / (true_positive + false_positive)
        if true_positive + false_positive
        else 1.0
    )
    recall = (
        true_positive / (true_positive + false_negative)
        if true_positive + false_negative
        else 1.0
    )
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    print(
        json.dumps(
            {
                "examples": len(examples),
                "true_positive_characters": true_positive,
                "false_positive_characters": false_positive,
                "false_negative_characters": false_negative,
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "leakage_rate": 1 - recall,
                "over_redaction_rate": (
                    false_positive / sum(len(example["text"]) for example in examples)
                    if any(example["text"] for example in examples)
                    else 0.0
                ),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    if sys.argv[1:2] == ["--phase1"]:
        # Use the module entry point from the repository root.
        from benchmarks.runners.privacy_eval import main as phase1

        del sys.argv[1]
        phase1()
        raise SystemExit(0)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--model-dir", type=Path, default=Path("models/horizon"))
    arguments = parser.parse_args()
    asyncio.run(evaluate(arguments.dataset, arguments.model_dir))
