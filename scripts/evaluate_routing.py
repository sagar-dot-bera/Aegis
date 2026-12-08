"""Evaluate local classifier tier predictions against a labeled JSON dataset."""

import argparse
import asyncio
import json
import sys
from pathlib import Path

from aegis.adapters.tamarillo import TamarilloClassifier


async def evaluate(path: Path, model_dir: Path, threshold: float) -> None:
    if not 0 < threshold < 1:
        raise ValueError("Threshold must be between zero and one")
    examples = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(examples, list) or not examples:
        raise ValueError("Dataset must be a nonempty JSON array")
    if any(
        not isinstance(item, dict)
        or not isinstance(item.get("text"), str)
        or item.get("tier") not in ("efficient", "capable")
        for item in examples
    ):
        raise ValueError("Each example needs text and an efficient or capable tier")
    classifier = TamarilloClassifier(model_dir)
    correct = baseline_efficient = baseline_capable = 0
    for example in examples:
        score = await classifier.classify(example["text"])
        expected = example["tier"]
        predicted = "capable" if score >= threshold else "efficient"
        correct += predicted == expected
        baseline_efficient += expected == "efficient"
        baseline_capable += expected == "capable"
    count = len(examples)
    print(
        json.dumps(
            {
                "examples": count,
                "threshold": threshold,
                "classifier_accuracy": correct / count,
                "always_efficient_accuracy": baseline_efficient / count,
                "always_capable_accuracy": baseline_capable / count,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    if sys.argv[1:2] == ["--phase1"]:
        # Use the module entry point from the repository root.
        from benchmarks.runners.classifier_eval import main as phase1

        del sys.argv[1]
        phase1()
        raise SystemExit(0)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--model-dir", type=Path, default=Path("models/tamarillo"))
    parser.add_argument("--threshold", type=float, default=0.3)
    arguments = parser.parse_args()
    asyncio.run(evaluate(arguments.dataset, arguments.model_dir, arguments.threshold))
