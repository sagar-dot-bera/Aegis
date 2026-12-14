"""Replay matched Phase 2 usage/outcomes and summarize Phase 4 release tests."""

import argparse
import asyncio
import json
import tomllib
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path
from statistics import mean, median
from xml.etree import ElementTree

from aegis.application.parallel_analysis import ComplexityDistribution
from aegis.application.routing import estimate_input_tokens
from aegis.application.threshold_router import ThresholdRouter
from aegis.application.token_estimation import LocalTokenEstimator, OutputTokenEstimator
from benchmarks.runners.common import summary, tokenizer, write_json
from benchmarks.runners.phase2_analysis import (
    oracle,
    pair_outcomes,
    request_for,
    routing_metrics,
)
from benchmarks.runners.phase3_evidence import compatibility
from benchmarks.runners.phase4_complexity import threshold


def token_error(reference_estimates):
    errors = [estimate - actual for actual, estimate in reference_estimates]
    return {
        "n": len(errors),
        "mean_signed_error": mean(errors),
        "mean_absolute_error": mean(map(abs, errors)),
        "median_absolute_error": median(map(abs, errors)),
        "mean_relative_absolute_error": mean(
            abs(estimate - actual) / max(actual, 1)
            for actual, estimate in reference_estimates
        ),
        "underestimates": sum(error < 0 for error in errors),
    }


def usage_report(records, models, generation, tamarillo):
    estimator = LocalTokenEstimator(
        {
            "tamarillo_proxy": lambda text: len(
                tamarillo.encode(text, add_special_tokens=False).ids
            )
        }
    )
    output = OutputTokenEstimator()
    rows = []
    tiers = {model["id"]: tier for tier, model in models.items()}
    for row in records:
        tier = tiers.get(row.get("provider_model"))
        if not (
            row["complete"]
            and row["usage"]
            and row["outbound_messages"]
            and tier is not None
        ):
            continue
        usage = row["usage"]
        if usage["input_tokens"] is None or usage["output_tokens"] is None:
            continue
        limit = generation["max_output_tokens"]
        request = request_for({"messages": row["outbound_messages"]})
        request = replace(request, max_output_tokens=limit)
        approximate = estimator.estimate_input(request, "gemini", None)
        proxy = estimator.estimate_input(request, "gemini", "tamarillo_proxy")
        rows.append(
            {
                "id": row["id"],
                "category": row.get("category", row["stage"]),
                "tier": tier,
                "actual_input": usage["input_tokens"],
                "actual_output": usage["output_tokens"],
                "utf8_upper_prior": estimate_input_tokens(request),
                "bytes_per_four_framed": approximate.cost_tokens,
                "tamarillo_framed_proxy": proxy.cost_tokens,
                "context_estimate": approximate.context_tokens,
                "expected_output": output.estimate(
                    request, approximate.cost_tokens, limit, 512
                ),
                "configured_output_max": limit,
            }
        )
    estimates = (
        "utf8_upper_prior",
        "bytes_per_four_framed",
        "tamarillo_framed_proxy",
        "context_estimate",
        "expected_output",
        "configured_output_max",
    )

    def aggregate(rows):
        return {
            metric: token_error(
                [
                    (
                        row[
                            "actual_output"
                            if metric in estimates[-2:]
                            else "actual_input"
                        ],
                        row[metric],
                    )
                    for row in rows
                ]
            )
            for metric in estimates
        }

    return {
        "reference": "Observed Phase 2 Gemini usage on the recorded outbound payload; not local-proxy token counts.",
        "overall": aggregate(rows),
        "by_category": {
            category: aggregate([row for row in rows if row["category"] == category])
            for category in sorted({row["category"] for row in rows})
        },
        "rows": rows,
    }


async def paired_report(outcomes, classifier, locked, models):
    pairs = pair_outcomes(outcomes, classifier)
    choices = defaultdict(dict)
    for name, settings in (
        ("threshold", locked["unguarded"]),
        ("threshold_guard", {**locked["unguarded"], "guard": "combined"}),
        ("combined_calibration", locked["combined"]),
    ):
        router = ThresholdRouter(threshold(settings))
        for pair in pairs:
            dist = (
                ComplexityDistribution(**pair["distribution"])
                if pair["distribution"]
                else None
            )
            choices[name][pair["task_id"]] = (
                await router.order_distribution(
                    request_for({"messages": pair["approved_messages"]}),
                    dist,
                    None,
                    ("efficient",),
                    ("capable",),
                )
            )[0]
    strategies = {
        "always_capable": lambda _: "capable",
        "always_efficient": lambda _: "efficient",
        "switchyard": lambda pair: pair["selected_tier"],
        "lowest_cost": lambda pair: pair["lowest_cost_tier"],
        "oracle": oracle,
        **{
            name: (lambda pair, table=table: table[pair["task_id"]])
            for name, table in choices.items()
        },
    }
    common = [
        pair
        for pair in pairs
        if all(
            pair[tier]["estimated_cost_usd"] is not None
            for tier in ("efficient", "capable")
        )
    ]
    disagreement = Counter()
    for pair in common:
        # Ranking uses the same request estimate for both models, with the
        # historical tariff for each tier. Actual realized costs vary by output.
        actual = min(models, key=lambda tier: pair[tier]["estimated_cost_usd"])
        prices = min(
            models,
            key=lambda tier: (
                models[tier]["input_per_million"] + models[tier]["output_per_million"]
            ),
        )
        disagreement["price_weight" if actual != prices else "agreement"] += 1
    return {
        "matched_pairs": len(pairs),
        "complete_common_cost_pairs": len(common),
        "model_tariff_ranking_vs_realized_cost": dict(disagreement),
        "both_models_failed": sum(
            not pair["efficient"]["passed"] and not pair["capable"]["passed"]
            for pair in pairs
        ),
        "all_pairs": {
            name: routing_metrics(pairs, choose)
            | {
                "historical_selected_latency_ms": summary(
                    [
                        pair[tier]["latency_ms"]
                        for pair in pairs
                        if (tier := choose(pair)) is not None
                    ]
                ),
            }
            for name, choose in strategies.items()
        },
        "common_cost_subset": {
            name: routing_metrics(common, choose) for name, choose in strategies.items()
        },
    }


def phase4_compatibility(junit, live_path):
    report = compatibility(junit)
    if not live_path.is_file():
        return report
    live = json.loads(live_path.read_bytes())
    for path in report["paths"]:
        if path["outbound"] != "gemini_native":
            continue
        checks = {
            row["mode"]: "passed" if row["passed"] else "not_verified"
            for row in live.get("routes", ())
            if row["protocol"] == path["inbound"]
        }
        if checks:
            path["live_smoke"] = {"model": live["model"], "modes": checks}
            path["live_provider"] = (
                "smoke_validated"
                if checks == {"buffered": "passed", "streaming": "passed"}
                else "partially_evaluated"
            )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--phase2", type=Path, default=Path("benchmarks/results/phase2")
    )
    parser.add_argument(
        "--phase2-config",
        type=Path,
        default=Path("benchmarks/configs/phase2.example.toml"),
    )
    parser.add_argument("--model-dir", type=Path, default=Path("models/tamarillo"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--junit", type=Path, required=True)
    args = parser.parse_args()
    config = tomllib.loads(args.phase2_config.read_text(encoding="utf-8"))
    old = {
        name: json.loads((args.phase2 / f"{name}.json").read_bytes())
        for name in ("summary", "local", "observations")
    }
    locked = json.loads((args.output / "calibration.json").read_bytes())["locked"]
    write_json(
        args.output / "tokens.json",
        usage_report(
            old["observations"],
            config["models"],
            config["generation"],
            tokenizer(args.model_dir),
        ),
    )
    write_json(
        args.output / "paired-outcomes.json",
        asyncio.run(
            paired_report(
                old["summary"]["outcomes"],
                old["local"]["classifier"],
                locked,
                config["models"],
            )
        ),
    )
    write_json(
        args.output / "compatibility.json",
        phase4_compatibility(args.junit, args.output / "live.json"),
    )
    samples = ElementTree.parse(args.junit).iter("testsuite")
    suites = [
        {
            key: suite.attrib[key]
            for key in ("name", "errors", "failures", "skipped", "tests", "time")
        }
        for suite in samples
    ]
    write_json(args.output / "tests.json", {"suites": suites})
    if not (args.output / "live.json").exists():
        write_json(
            args.output / "live.json",
            {
                "status": "not_evaluated",
                "generation_attempts": 0,
                "actual_external_spend_usd": 0,
                "reason": "No live smoke results exist in this output directory.",
                "historical_ledger": "../phase2/attempts.json",
            },
        )


if __name__ == "__main__":
    main()
