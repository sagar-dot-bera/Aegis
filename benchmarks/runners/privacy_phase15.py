"""Compare frozen privacy cohorts using the unchanged Phase 1 scorer."""

import argparse
import asyncio
import hashlib
import inspect
import json
from pathlib import Path

from aegis.adapters.detection import PatternDetector
from aegis.adapters.horizon import HorizonDetector
from aegis.adapters.presidio_detection import PresidioDetector
from benchmarks.datasets.privacy.prepare import TERMS as REGRESSION_TERMS
from benchmarks.datasets.privacy.prepare_phase15 import TERMS as FRESH_TERMS
from benchmarks.runners.common import metadata, summary, write_json
from benchmarks.runners.plot_results import category_coverage
from benchmarks.runners.privacy_eval import THRESHOLDS, measure, summarize


def arm_summary(rows):
    slices = {
        "overall": rows,
        "clean": [row for row in rows if row["condition"] == "clean"],
        "noisy": [row for row in rows if row["condition"] == "noisy"],
        "boundary": [row for row in rows if row["crosses_window"]],
        "conversation": [row for row in rows if row["messages"] > 1],
    }
    return {
        "slices": {name: summarize(items) for name, items in slices.items()},
        "category_character_coverage": category_coverage(rows),
        "request_latency_ms": summary([row["ms"] for row in rows]),
        "raw": rows,
    }


async def corpus(path, terms, baseline_only):
    data = path.read_bytes()
    rows = json.loads(data)
    calibration = [item for item in rows if item["split"] == "calibration"]
    held_out = [item for item in rows if item["split"] == "test"]
    assert calibration and held_out
    base = {
        "dataset_sha256": hashlib.sha256(data).hexdigest(),
        "calibration_requests": len(calibration),
        "test_requests": len(held_out),
    }
    model_dir = Path("models/horizon")
    if baseline_only:
        horizon = HorizonDetector(model_dir, 0.3)
        await horizon.detect("A benign warm-up.")
        raw = await measure(
            held_out,
            PatternDetector(terms),
            PresidioDetector(terms),
            horizon,
            {"original": ("presidio", "regex", "horizon")},
        )
        return {
            **base,
            "threshold": 0.3,
            "arms": {"original": arm_summary(raw["original"])},
        }

    # An alternate PYTHONPATH supplies the immutable Phase 1 source to the
    # baseline command. Import the new adapter only in the treatment process.
    from aegis.adapters.hybrid_detection import HybridDetector

    async def evaluate(rows, detector):
        await detector.detect("A benign warm-up.")
        return (await measure(rows, None, None, detector, {"hybrid": ("horizon",)}))[
            "hybrid"
        ]

    grid = {}
    for threshold in THRESHOLDS:
        detector = HybridDetector(HorizonDetector(model_dir, threshold), terms)
        grid[str(threshold)] = arm_summary(await evaluate(calibration, detector))

    def rank(threshold):
        metrics = grid[str(threshold)]["slices"]["overall"]
        return metrics["character"]["f1"], -metrics["leakage"], threshold

    best = max(THRESHOLDS, key=rank)
    horizon = HorizonDetector(model_dir, best)
    arms = {}
    for name, settings in (
        ("improved", {}),
        ("no_normalization", {"normalization": False}),
        ("no_additional_recognizers", {"additional": False}),
    ):
        arms[name] = arm_summary(
            await evaluate(held_out, HybridDetector(horizon, terms, **settings))
        )
        print(f"{path.name}: {name} complete", flush=True)
    return {**base, "threshold": best, "calibration_grid": grid, "arms": arms}


async def run(args):
    using_phase1 = "additional" not in inspect.signature(PatternDetector).parameters
    if using_phase1 != args.baseline:
        raise RuntimeError(
            "Source mismatch: select the Phase 1 snapshot only for --baseline"
        )
    info = {"phase1_snapshot": args.baseline, "environment": metadata(), "cohorts": {}}
    for label, path, terms in (
        ("fresh", args.fresh, FRESH_TERMS),
        ("regression", args.regression, REGRESSION_TERMS),
    ):
        info["cohorts"][label] = await corpus(path, terms, args.baseline)
        write_json(args.output, info)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("regression", type=Path)
    parser.add_argument("fresh", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--baseline",
        action="store_true",
        help="Run with the original Phase 1 src first on PYTHONPATH",
    )
    asyncio.run(run(parser.parse_args()))


if __name__ == "__main__":
    main()
