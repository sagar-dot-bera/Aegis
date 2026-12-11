"""Phase 2 entry point: dry-run, local evidence, opt-in live execution and replay."""

import argparse
import asyncio
import csv
import json
import logging
import platform
import re
import sys
import tomllib
from datetime import UTC, date, datetime
from pathlib import Path

from benchmarks.runners.common import SEED, metadata, write_json
from benchmarks.runners.phase2_data import (
    DATASETS,
    VERSION,
    load_dataset,
    sample,
    stable_id,
)
from benchmarks.runners.phase2_live import confirm_models, gemini_key, run_jobs
from benchmarks.runners.request_budget import (
    CAPS,
    PILOT_LIMIT,
    BudgetStop,
    Limits,
    RequestBudget,
)

EXAMPLE = Path("benchmarks/configs/phase2.example.toml")
RESULTS = Path("benchmarks/results/phase2")
STARTING_COMMIT = "8a0438098ccc3c1d163590b8d683b1112f70cda7"


def load_config(path):
    with path.open("rb") as source:
        config = tomllib.load(source)
    exp = config["experiment"]
    values = {
        "max_attempts_per_run": (1, PILOT_LIMIT),
        "routing_samples": (0, 40),
        "privacy_samples": (0, 10),
        "consistency_samples": (0, 5),
        "max_attempts_per_request": (1, 3),
    }
    for key, (low, high) in values.items():
        if type(exp[key]) is not int or not low <= exp[key] <= high:
            raise ValueError(f"Invalid experiment setting: {key}")
    if (
        set(exp)
        != set(values)
        | {
            "name",
            "project_free_tier_confirmed",
            "pricing_verified_on",
            "pricing_source",
            "quotas_source",
        }
        or set(config["limits"]) != {"daily", "rpm", "tpm"}
        or set(config["calibration"]) != {"strong_thresholds", "confidence_thresholds"}
    ):
        raise ValueError("Unexpected Phase 2 configuration keys")
    models = config["models"]
    if not {"efficient"} <= models.keys() <= {"efficient", "capable"}:
        raise ValueError("Configure efficient and optionally capable models")
    if len({model["id"] for model in models.values()}) != len(models):
        raise ValueError("Efficient and capable models must be distinct")
    if any(
        not re.fullmatch(r"gemini-[a-z0-9.-]+", model["id"])
        for model in models.values()
    ):
        raise ValueError("Invalid Gemini model identifier")
    known_fields = {
        "id",
        "version",
        "free_standard_text",
        "features",
        "input_per_million",
        "output_per_million",
        "cached_input_per_million",
        "prices_valid_through",
    }
    if any(set(model) - known_fields for model in models.values()):
        raise ValueError("Unexpected model configuration keys")
    generation = config["generation"]
    if (
        set(generation) != {"max_output_tokens", "temperature"}
        or type(generation["max_output_tokens"]) is not int
        or not 1 <= generation["max_output_tokens"] <= 8192
        or not 0 <= generation["temperature"] <= 2
    ):
        raise ValueError("Invalid generation configuration")
    return config


def gate_live(config):
    exp = config["experiment"]
    if exp.get("project_free_tier_confirmed") is not True:
        raise BudgetStop(
            "AI Studio Free Tier and disabled billing are not confirmed for this key's project"
        )
    if exp["pricing_source"] != "https://ai.google.dev/gemini-api/docs/pricing":
        raise BudgetStop("Official pricing verification is required")
    today = datetime.now(UTC).date()
    verified = date.fromisoformat(exp["pricing_verified_on"])
    if not 0 <= (today - verified).days <= 30:
        raise BudgetStop("Official pricing requires current verification")
    for model in config["models"].values():
        if model.get("free_standard_text") is not True or not model.get("version"):
            raise BudgetStop(
                "Model free-tier text eligibility or version is unverified"
            )
        if "prices_valid_through" in model and today > date.fromisoformat(
            model["prices_valid_through"]
        ):
            raise BudgetStop("Dated paid-tier pricing requires reverification")
        if min(model["input_per_million"], model["output_per_million"]) <= 0:
            raise BudgetStop("Published paid-tier prices must be specified")
    return Limits(**config["limits"])


def make_plan(config, route_rows, privacy_rows, *, routing_digest, privacy_digest):
    exp = config["experiment"]
    models = {tier: item["id"] for tier, item in config["models"].items()}
    preferred = models.get("capable", models["efficient"])
    jobs = []

    def add(
        stage, model, row, *, variant="tokenize", stream=False, direct=False, **options
    ):
        job = {
            "stage": stage,
            "model": model,
            "task_id": row["task_id"],
            "messages": row["messages"],
            "variant": variant,
            "stream": stream,
            "direct": direct,
            **options,
        }
        job["id"] = stable_id(
            {
                "job": job,
                "name": exp["name"],
                "version": VERSION,
                "generation": config["generation"],
                "dataset": privacy_digest if stage == "privacy" else routing_digest,
                "model_versions": [
                    (item["id"], item["version"]) for item in config["models"].values()
                ],
            }
        )
        jobs.append(job)

    turns = {
        "task_id": "smoke-turns",
        "messages": [
            {"role": "system", "content": "Answer only with the final requested word."},
            {"role": "user", "content": "The chosen colour is lilac."},
            {"role": "assistant", "content": "Noted."},
            {"role": "user", "content": "What is the chosen colour?"},
        ],
    }
    echo = {
        "task_id": "smoke-placeholder",
        "messages": [
            {
                "role": "user",
                "content": "Repeat the fictional address exactly: lilac-sparrow@example.invalid",
            },
        ],
    }
    add("smoke", preferred, turns, expected="lilac")
    if models["efficient"] != preferred:
        add("smoke", models["efficient"], turns, expected="lilac")
    add("smoke", "auto", turns, expected="lilac")
    add("smoke", preferred, echo, stream=True, expected="lilac-sparrow@example.invalid")
    add(
        "smoke",
        preferred,
        {
            "task_id": "smoke-privacy-summary",
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "Summarize in one sentence, keeping the exact fictional contact address: "
                        "A trail cleanup was moved to Friday. Contact lilac-sparrow@example.invalid to join."
                    ),
                }
            ],
        },
        stream=True,
        expected_contains=["Friday", "lilac-sparrow@example.invalid"],
    )
    add("smoke", preferred, echo, sensitivity="restricted", expected_status=403)
    add("smoke", preferred, echo, sensitivity="confidential", expected_status=403)
    add("smoke", preferred, echo, authorized=False, expected_status=401)
    add(
        "smoke", preferred, turns, variant="redact", expected="lilac", probe="transport"
    )
    add(
        "smoke",
        preferred,
        echo,
        stream=True,
        expected="lilac-sparrow@example.invalid",
        probe="termination",
    )
    add(
        "smoke",
        preferred,
        echo,
        stream=True,
        expected="lilac-sparrow@example.invalid",
        probe="termination-after-adapter-fix",
    )
    add(
        "smoke",
        preferred,
        echo,
        stream=True,
        expected="lilac-sparrow@example.invalid",
        probe="terminal-metadata-and-eof",
    )

    for row in sample(route_rows, exp["routing_samples"]):
        for tier, model in models.items():
            add(
                "routing",
                model,
                row,
                variant="redact",
                split=row["split"],
                category=row["category"],
                tier=tier,
            )
    for variant in ("original", "redact", "tokenize"):
        for row in sample(privacy_rows, exp["privacy_samples"]):
            add(
                "privacy",
                preferred,
                row,
                variant=variant,
                stream=row["stream"],
                direct=variant == "original",
            )
    # Alternate the order to avoid systematically assigning cold connections to one path.
    latency_requests = [
        ("short", False, [{"role": "user", "content": "Reply with the word dawn."}]),
        (
            "short",
            True,
            [{"role": "user", "content": "Give three colours, separated by commas."}],
        ),
        (
            "medium",
            False,
            [
                {
                    "role": "user",
                    "content": "Read this refrain. " * 24
                    + "Reply with its first word.",
                }
            ],
        ),
        (
            "long",
            False,
            [
                {
                    "role": "user",
                    "content": "A brass owl rests on the porch. " * 120
                    + "Name the animal.",
                }
            ],
        ),
        ("multi_turn", False, turns["messages"]),
    ]
    for n, (length, stream, messages) in enumerate(latency_requests):
        for repeat in range(1 if length == "long" else 2):
            for direct in (bool(repeat), not bool(repeat)):
                add(
                    "latency",
                    preferred,
                    {"task_id": f"latency-{n}-{repeat}", "messages": messages},
                    stream=stream,
                    direct=direct,
                    variant="redact",
                    prompt_class=length,
                    repeat=repeat,
                )
    for row in sample(route_rows, min(len(route_rows), 2)):
        add(
            "latency", "auto", row, variant="redact", prompt_class="automatic", repeat=0
        )
    consistency = sample(route_rows, min(len(route_rows), exp["consistency_samples"]))
    if exp["consistency_samples"] and privacy_rows:
        consistency = consistency[:-1] + [privacy_rows[0]]
    for row in consistency:
        for tier, model in models.items():
            for repeat in range(2):
                add("consistency", model, row, repeat=repeat, tier=tier)
    return jobs


def dry_summary(config, jobs, datasets):
    output_tokens = config["generation"]["max_output_tokens"]
    generating = [job for job in jobs if not job.get("expected_status")]
    planned = {
        stage: sum(job["stage"] == stage for job in generating) for stage in CAPS
    }
    upper_count = sum(
        min(CAPS[stage], count * config["experiment"]["max_attempts_per_request"])
        for stage, count in planned.items()
    )
    estimated = sum(
        32
        + output_tokens
        + sum(8 + len(m["content"].encode()) for m in job["messages"])
        for job in generating
    )
    return {
        "starting_commit": STARTING_COMMIT,
        "version": VERSION,
        "seed": SEED,
        "datasets": datasets,
        "config": {
            name: config[name]
            for name in ("experiment", "limits", "generation", "models", "calibration")
        },
        "planned_first_attempts": planned,
        "max_attempts_per_session": min(
            upper_count, config["experiment"]["max_attempts_per_run"]
        ),
        "max_attempts_including_retries": upper_count,
        "hard_pilot_ceiling": PILOT_LIMIT,
        "experiment_allocations": CAPS,
        "planning_token_reservations_first_attempts": estimated,
        "planned_zero_attempt_controls": len(jobs) - len(generating),
        "estimated_actual_expenditure_usd": 0,
    }


def export_raw(budget, output):
    records = budget.results()
    attempts = budget.attempts()
    for name, items in (("observations", records), ("attempts", attempts)):
        write_json(output / f"{name}.json", items)
    fields = [
        "id",
        "stage",
        "task_id",
        "model",
        "provider_model",
        "variant",
        "stream",
        "complete",
        "gateway_status",
        "provider_status",
        "latency_ms",
        "provider_ms",
        "attempts",
        "truncated",
        "finish_reason",
        "estimated_cost_usd",
        "missing_usage_attempts",
    ]
    with (output / "observations.csv").open(
        "w", encoding="utf-8", newline=""
    ) as target:
        writer = csv.DictWriter(target, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)
    return records, attempts


def report_scope(jobs, records, attempts):
    """Keep the pilot ledger global, but compare only the requested jobs."""
    ids = {job["id"] for job in jobs}
    observations = [record for record in records if record["id"] in ids]
    selected_attempts = [attempt for attempt in attempts if attempt["result_id"] in ids]
    scope = {
        "planned_jobs": len(ids),
        "selected_observations": len(observations),
        "excluded_observations": len(records) - len(observations),
        "pilot_attempts": len(attempts),
        "excluded_attempts": len(attempts) - len(selected_attempts),
    }
    return observations, selected_attempts, scope


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("plan", "local", "live", "report"))
    parser.add_argument("--config", type=Path, default=EXAMPLE)
    parser.add_argument("--output", type=Path, default=RESULTS)
    parser.add_argument("--stage", choices=tuple(CAPS))
    args = parser.parse_args()
    # Prevent dependency debug logs (e.g. auth headers) in user configurations.
    logging.disable(logging.CRITICAL)
    try:
        return execute(args)
    except BudgetStop as exc:
        print(f"Stopped safely: {exc}", file=sys.stderr)
        return 2
    except (ValueError, KeyError, OSError) as exc:
        print(
            f"Phase 2 configuration or local artifact error: {type(exc).__name__}",
            file=sys.stderr,
        )
        return 2


def execute(args):
    config = load_config(args.config)
    routes, routing_digest = load_dataset(DATASETS / "outcomes/pilot.json")
    privacy, privacy_digest = load_dataset(DATASETS / "privacy/phase2_quality.json")
    jobs = make_plan(
        config,
        routes,
        privacy,
        routing_digest=routing_digest,
        privacy_digest=privacy_digest,
    )
    if args.stage is not None:
        jobs = [job for job in jobs if job["stage"] == args.stage]
    plan = dry_summary(
        config,
        jobs,
        {
            "routing": {"samples": len(routes), "sha256": routing_digest},
            "privacy": {"samples": len(privacy), "sha256": privacy_digest},
        },
    )
    if args.command in ("plan", "live"):
        print(json.dumps(plan, indent=2))
        write_json(
            args.output
            / ("plan.json" if args.stage is None else f"plan-{args.stage}.json"),
            plan,
        )
    if args.command == "plan":
        return 0
    if args.command == "local":
        from benchmarks.runners.phase2_analysis import collect_local

        try:
            environment = metadata()
        except ModuleNotFoundError:  # optional psutil in older benchmark environments
            import onnxruntime

            environment = {
                "python": platform.python_version(),
                "platform": platform.platform(),
                "onnxruntime": onnxruntime.__version__,
                "processor": platform.processor(),
            }
        write_json(
            args.output / "environment.json",
            environment | {"starting_commit": STARTING_COMMIT},
        )
        asyncio.run(collect_local(args.output, config, routes, privacy))
        return 0
    budget = RequestBudget(
        RESULTS / "pilot.sqlite3",
        run_limit=config["experiment"]["max_attempts_per_run"],
    )
    try:
        if args.command == "live":
            limits = gate_live(config)
            key = gemini_key()

            async def run():
                await confirm_models(key, config["models"])
                await run_jobs(jobs, key, config, budget, limits)

            asyncio.run(run())
    finally:
        records, attempts = export_raw(budget, args.output)
        budget.close()
    if args.command == "report":
        from benchmarks.runners.phase2_analysis import summarize

        selected, selected_attempts, scope = report_scope(jobs, records, attempts)
        summarize(
            args.output, config, routes, privacy, selected, selected_attempts, scope
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
