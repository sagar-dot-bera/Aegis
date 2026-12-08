"""Calibrate and evaluate the existing Aegis detectors on annotated messages."""

import argparse
import asyncio
import hashlib
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

from aegis.adapters.detection import PatternDetector
from aegis.adapters.horizon import HorizonDetector
from aegis.adapters.presidio_detection import PresidioDetector
from aegis.application.evaluation import score_detection
from aegis.application.privacy import merge_spans
from aegis.domain.contracts import EntitySpan
from benchmarks.datasets.privacy.prepare import TERMS
from benchmarks.runners.common import metadata, prf, ratio, summary, write_json

ALIASES = {"PERSON": "NAME", "STREET_ADDRESS": "ADDRESS", "CREDIT_CARD": "PAYMENT_CARD"}
THRESHOLDS = (0.3, 0.5, 0.7, 0.9)


def canonical(category):
    return ALIASES.get(category, category)


def keys(spans, message_index):
    return {
        (message_index, span.start, span.end, canonical(category))
        for span in spans
        for category in span.categories | {span.entity_type}
    }


def summarize(rows):
    characters, exact = Counter(), Counter()
    by_category = defaultdict(Counter)
    for row in rows:
        characters.update(row["characters"])
        predicted, expected = set(row["predicted"]), set(row["expected"])
        for kind, spans in (
            ("tp", predicted & expected),
            ("fp", predicted - expected),
            ("fn", expected - predicted),
        ):
            exact[kind] += len(spans)
            for _, _, _, category in spans:
                by_category[category][kind] += 1
    results = {
        "requests": len(rows),
        "character": prf(characters["tp"], characters["fp"], characters["fn"]),
        "exact_entity": prf(exact["tp"], exact["fp"], exact["fn"]),
        "entity_exact_match_accuracy": ratio(exact["tp"], sum(exact.values())),
        "all_entities_exact_request_rate": ratio(
            sum(set(row["expected"]) == set(row["predicted"]) for row in rows),
            len(rows),
        ),
        "leakage": ratio(characters["fn"], characters["tp"] + characters["fn"]),
        "requests_with_leakage": ratio(
            sum(row["characters"]["fn"] > 0 for row in rows), len(rows)
        ),
        "over_redaction": ratio(characters["fp"], characters["non_sensitive"]),
        "negative_false_positive_rate": ratio(
            sum(not row["expected"] and bool(row["predicted"]) for row in rows),
            sum(not row["expected"] for row in rows),
        ),
        "by_category": {
            category: prf(values["tp"], values["fp"], values["fn"])
            for category, values in sorted(by_category.items())
        },
        "latency": summary([row["ms"] for row in rows]),
    }
    return results


async def measure(rows, patterns, presidio, horizon, configurations):
    results = {name: [] for name in configurations}
    for item in rows:
        state = {
            name: {
                "characters": Counter(),
                "predicted": set(),
                "expected": set(),
                "ms": 0.0,
            }
            for name in configurations
        }
        for index, message in enumerate(item["messages"]):
            content = message["text"]
            expected = tuple(
                EntitySpan(span["start"], span["end"], span["category"], 1.0)
                for span in message["spans"]
            )
            detected = {}
            needed = {part for parts in configurations.values() for part in parts}
            for name, detector in (
                ("regex", patterns),
                ("presidio", presidio),
                ("horizon", horizon),
            ):
                if name not in needed:
                    continue
                start = time.perf_counter()
                spans = await detector.detect(content)
                detected[name] = spans, (time.perf_counter() - start) * 1000
            for name, parts in configurations.items():
                evidence = tuple(span for part in parts for span in detected[part][0])
                start = time.perf_counter()
                merged = merge_spans(content, evidence)
                merge_ms = (time.perf_counter() - start) * 1000
                score = score_detection(content, expected, merged)
                row = state[name]
                row["ms"] += merge_ms + sum(detected[part][1] for part in parts)
                row["characters"].update(
                    tp=score.true_positive,
                    fp=score.false_positive,
                    fn=score.false_negative,
                    non_sensitive=len(content)
                    - score.true_positive
                    - score.false_negative,
                )
                row["expected"].update(keys(expected, index))
                # Score typed post-merge evidence, the spans consumed by policy.
                row["predicted"].update(keys(merged, index))
        for name, row in state.items():
            results[name].append(
                {
                    **row,
                    "id": item["id"],
                    "condition": item["condition"],
                    "variation": item["variation"],
                    "crosses_window": item["crosses_window"],
                    "messages": len(item["messages"]),
                    "predicted": sorted(row["predicted"]),
                    "expected": sorted(row["expected"]),
                }
            )
    return results


async def evaluate(args):
    content = args.dataset.read_bytes()
    rows = json.loads(content)
    splits = {
        split: [row for row in rows if row["split"] == split]
        for split in ("calibration", "test")
    }
    if not all(splits.values()):
        raise ValueError("Both calibration and test splits must be nonempty")
    patterns, presidio = PatternDetector(TERMS), PresidioDetector(TERMS)
    hybrid = ("presidio", "regex", "horizon")
    calibration = {}
    for threshold in THRESHOLDS:
        horizon = HorizonDetector(args.model_dir, threshold)
        await horizon.detect("A benign warm-up.")
        raw = await measure(
            splits["calibration"],
            patterns,
            presidio,
            horizon,
            {"hybrid": hybrid, "horizon": ("horizon",)},
        )
        calibration[str(threshold)] = {
            name: {"summary": summarize(items), "raw": items}
            for name, items in raw.items()
        }

    # Prefer character F1, breaking ties in favor of less leakage then higher threshold.
    def rank(threshold):
        metrics = calibration[str(threshold)]["hybrid"]["summary"]
        return metrics["character"]["f1"], -metrics["leakage"], threshold

    chosen = max(THRESHOLDS, key=rank)
    horizon = HorizonDetector(args.model_dir, chosen)
    await horizon.detect("A benign warm-up.")
    test = await measure(
        splits["test"],
        patterns,
        presidio,
        horizon,
        {
            "regex": ("regex",),
            "presidio_custom": ("presidio", "regex"),
            "horizon": ("horizon",),
            "hybrid": hybrid,
        },
    )
    report = {
        name: {
            "all": summarize(items),
            "clean": summarize([row for row in items if row["condition"] == "clean"]),
            "noisy": summarize([row for row in items if row["condition"] == "noisy"]),
            "window_boundary": summarize(
                [row for row in items if row["crosses_window"]]
            ),
            "multimessage": summarize([row for row in items if row["messages"] > 1]),
            "raw": items,
        }
        for name, items in test.items()
    }
    write_json(
        args.output,
        {
            "environment": metadata(),
            "dataset_sha256": hashlib.sha256(content).hexdigest(),
            "selected_threshold": chosen,
            "configured_terms": TERMS,
            "calibration": calibration,
            "test": report,
        },
    )
    print(
        f"Selected Horizon threshold {chosen}; evaluated {len(splits['test'])} held-out requests"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model-dir", type=Path, default=Path("models/horizon"))
    asyncio.run(evaluate(parser.parse_args()))


if __name__ == "__main__":
    main()
