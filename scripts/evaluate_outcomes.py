"""Compare paired gateway and baseline outcomes from a JSON evaluation dataset.

Each row contains nonnegative baseline_cost and gateway_cost and quality scores
baseline_quality and gateway_quality on the same positive, higher-is-better scale.
"""

import argparse
import json
import math
from pathlib import Path


def evaluate(path: Path) -> dict[str, float | int | None]:
    rows = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(rows, list) or not rows:
        raise ValueError("Dataset must be a nonempty JSON array")
    fields = ("baseline_cost", "gateway_cost", "baseline_quality", "gateway_quality")
    totals = dict.fromkeys(fields, 0.0)
    for row in rows:
        if not isinstance(row, dict):
            raise TypeError("Each evaluation row must be an object")
        for field in fields:
            value = row.get(field)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value < 0
            ):
                raise ValueError(f"Invalid {field}")
            totals[field] += value
    baseline_cost = totals["baseline_cost"]
    baseline_quality = totals["baseline_quality"]
    return {
        "examples": len(rows),
        "baseline_cost": baseline_cost,
        "gateway_cost": totals["gateway_cost"],
        "cost_reduction_fraction": (1 - totals["gateway_cost"] / baseline_cost)
        if baseline_cost
        else None,
        "baseline_mean_quality": baseline_quality / len(rows),
        "gateway_mean_quality": totals["gateway_quality"] / len(rows),
        "quality_retention_fraction": totals["gateway_quality"] / baseline_quality
        if baseline_quality
        else None,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    arguments = parser.parse_args()
    print(json.dumps(evaluate(arguments.dataset), indent=2, allow_nan=False))
