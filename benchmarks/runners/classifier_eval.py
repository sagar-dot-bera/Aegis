"""Measure Tamarillo complexity and actual native Switchyard routing offline."""

import argparse
import asyncio
import hashlib
import itertools
import json
import time
from collections import Counter
from pathlib import Path

from aegis.adapters.switchyard_router import SwitchyardRouter
from aegis.adapters.tamarillo import TamarilloClassifier
from aegis.domain.contracts import InferenceRequest, Message
from benchmarks.runners.common import (
    metadata,
    prf,
    ratio,
    summary,
    tokenizer,
    write_json,
)

LABELS = ("strong", "moderate", "weak")
CONFIDENCE = (0.4, 0.5, 0.6, 0.75)
STRONG = (0.2, 0.3, 0.45, 0.6)


def classification(rows):
    matrix = {label: {p: 0 for p in (*LABELS, "oversized")} for label in LABELS}
    for row in rows:
        matrix[row["label"]][row["predicted"]] += 1
    by_class = {}
    for label in LABELS:
        tp = matrix[label][label]
        support = sum(matrix[label].values())
        by_class[label] = {
            **prf(
                tp, sum(counts[label] for counts in matrix.values()) - tp, support - tp
            ),
            "support": support,
        }
    distribution = Counter()
    for row in rows:
        value = row["confidence"]
        distribution[
            "oversized" if value is None else f"{min(9, int(value * 10)) / 10:.1f}"
        ] += 1
    return {
        "count": len(rows),
        "accuracy_including_abstentions": ratio(
            sum(matrix[label][label] for label in LABELS), len(rows)
        ),
        "macro_f1": sum(metrics["f1"] for metrics in by_class.values()) / len(LABELS),
        "weighted_f1": ratio(
            sum(metrics["f1"] * metrics["support"] for metrics in by_class.values()),
            len(rows),
        ),
        "by_class": by_class,
        "confusion": matrix,
        "confidence_bins": dict(sorted(distribution.items())),
        "oversized": distribution["oversized"],
        "latency": summary([row["ms"] for row in rows]),
    }


async def route(rows, threshold, confidence, requests):
    router = SwitchyardRouter(threshold)
    records = []
    for row in rows:
        score = (
            row["distribution"]["strong"]
            if row["confidence"] is not None and row["confidence"] >= confidence
            else None
        )
        selected = await router.order(
            requests[row["id"]], score, ("efficient",), ("capable",)
        )
        expected = "capable" if score is None or score >= threshold else "efficient"
        if selected[0] != expected or not set(selected) <= {"capable", "efficient"}:
            raise AssertionError(
                f"Switchyard disagreed with threshold rule for {row['id']}"
            )
        records.append(
            {
                "id": row["id"],
                "label": row["label"],
                "tier": selected[0],
                "fallback": score is None,
                "oversized": row["predicted"] == "oversized",
            }
        )
    bad = sum(row["tier"] == "efficient" and row["label"] != "weak" for row in records)
    weak_efficiency = sum(
        row["tier"] == "efficient" and row["label"] == "weak" for row in records
    )
    return {
        "strong_threshold": threshold,
        "min_confidence": confidence,
        "incorrect_efficient_rate": ratio(
            bad, sum(row["label"] != "weak" for row in records)
        ),
        "weak_efficient_rate": ratio(
            weak_efficiency, sum(row["label"] == "weak" for row in records)
        ),
        "low_confidence_fallback_rate": ratio(
            sum(row["fallback"] and not row["oversized"] for row in records),
            len(records),
        ),
        "fallback_rate": ratio(sum(row["fallback"] for row in records), len(records)),
        "oversized_capable": sum(
            row["oversized"] and row["tier"] == "capable" for row in records
        ),
        "decisions": records,
    }


async def evaluate(args):
    dataset = args.dataset.read_bytes()
    examples = json.loads(dataset)
    encoder = tokenizer(args.model_dir)
    classifier = TamarilloClassifier(args.model_dir)
    await classifier.classify_distribution("What is a tree?")
    rows, requests = [], {}
    for item in examples:
        text = item["text"]
        tokens = len(encoder.encode(text).ids)
        started = time.perf_counter()
        try:
            dist = await classifier.classify_distribution(text)
        except ValueError:
            if tokens <= 2048:
                raise
            dist = None
        if (dist is None) != (tokens > 2048):
            raise AssertionError(
                "Oversized input did not produce the documented fallback"
            )
        elapsed = (time.perf_counter() - started) * 1000
        distribution = {label: getattr(dist, label) for label in LABELS} if dist else {}
        rows.append(
            {
                **{key: item[key] for key in ("id", "family", "split", "label")},
                "tokens": tokens,
                "distribution": distribution,
                "confidence": max(distribution.values(), default=None),
                "predicted": max(distribution, key=distribution.get)
                if distribution
                else "oversized",
                "ms": elapsed,
            }
        )
        requests[item["id"]] = InferenceRequest("mock", (Message("user", text),), False)
    calibration = [row for row in rows if row["split"] == "calibration"]
    test = [row for row in rows if row["split"] == "test"]
    if not calibration or not test:
        raise ValueError("Both calibration and test splits must be nonempty")
    grid = [
        await route(calibration, threshold, confidence, requests)
        for threshold, confidence in itertools.product(STRONG, CONFIDENCE)
    ]
    # Penalize false-efficient decisions twice as much as lost weak-tier selections.
    chosen = min(
        grid,
        key=lambda row: (
            2 * row["incorrect_efficient_rate"] - row["weak_efficient_rate"],
            row["incorrect_efficient_rate"],
            row["fallback_rate"],
        ),
    )
    selected = await route(
        test, chosen["strong_threshold"], chosen["min_confidence"], requests
    )
    default = await route(test, 0.3, 0.5, requests)
    write_json(
        args.output,
        {
            "environment": metadata(),
            "dataset_sha256": hashlib.sha256(dataset).hexdigest(),
            "calibration_grid": grid,
            "selected_test_policy": selected,
            "default_test_policy": default,
            "calibration": classification(calibration),
            "test": classification(test),
            "test_at_most_2048_tokens": classification(
                [row for row in test if row["tokens"] <= 2048]
            ),
            "test_by_family": {
                family: classification([row for row in test if row["family"] == family])
                for family in sorted({row["family"] for row in test})
            },
            "raw": rows,
        },
    )
    print(f"Evaluated {len(test)} held-out prompts against native Switchyard")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model-dir", type=Path, default=Path("models/tamarillo"))
    asyncio.run(evaluate(parser.parse_args()))


if __name__ == "__main__":
    main()
