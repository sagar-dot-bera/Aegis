"""Local diagnostics and offline outcome replay; this module never calls Gemini."""

import asyncio
import csv
import itertools
import json
import math
import re
import statistics
import time
from dataclasses import asdict
from pathlib import Path

from aegis.adapters.bounded_executor import BoundedExecutor
from aegis.adapters.horizon import HorizonDetector
from aegis.adapters.hybrid_detection import HybridDetector
from aegis.adapters.switchyard_router import SwitchyardRouter
from aegis.adapters.tamarillo import TamarilloClassifier
from aegis.adapters.vault import MemoryVault
from aegis.application.parallel_analysis import ParallelAnalysis
from aegis.application.privacy import (
    PrivacyProcessor,
    Rule,
    combine_rules,
    merge_spans,
    restore_response,
)
from aegis.application.timing import request_timings
from aegis.domain.contracts import (
    InferenceRequest,
    Message,
    PrivacyAction,
    RequestContext,
)
from benchmarks.runners.common import summary, write_json
from benchmarks.runners.phase2_data import grade
from benchmarks.runners.phase2_live import PLACEHOLDER

DESTINATIONS = frozenset({"gemini"})


def request_for(row):
    return InferenceRequest(
        "auto", tuple(Message(**message) for message in row["messages"])
    )


def rate(count, denominator):
    if not denominator:
        return {"count": count, "n": denominator, "rate": None, "wilson95": None}
    p = count / denominator
    z = 1.959963984540054
    center = (p + z**2 / (2 * denominator)) / (1 + z**2 / denominator)
    half = (
        z
        * math.sqrt(p * (1 - p) / denominator + z**2 / (4 * denominator**2))
        / (1 + z**2 / denominator)
    )
    return {
        "count": count,
        "n": denominator,
        "rate": p,
        "wilson95": [max(0, center - half), min(1, center + half)],
    }


def policy(variant):
    return combine_rules((Rule(PrivacyAction(variant), DESTINATIONS),), frozenset())


async def collect_local(output, config, routes, privacy):
    vault = MemoryVault()
    executor = BoundedExecutor(2, 16)
    try:
        import psutil

        proc = psutil.Process()
        memory_before = proc.memory_info().rss
        cpu_before = time.process_time()
        started = time.perf_counter()
        detector = HybridDetector(
            HorizonDetector(Path("models/horizon"), 0.5, executor, 1),
            ("Velvet Gable Zephyr",),
            executor,
        )
        classifier = TamarilloClassifier(Path("models/tamarillo"), executor, 1)
        processor = PrivacyProcessor((detector,), vault)
        startup_ms = (time.perf_counter() - started) * 1000
        analysis = ParallelAnalysis(processor, classifier, 0.5)
        switchyard = SwitchyardRouter(0.3)
        classification = []
        for row in routes:
            request = request_for(row)
            context = RequestContext(row["task_id"], "phase2")
            start = time.perf_counter()
            timings = {}
            token = request_timings.set(timings)
            try:
                result = await analysis.analyze(context, request, policy("redact"))
                selection = await switchyard.order(
                    result.sanitized,
                    result.strong_probability,
                    ("efficient",),
                    ("capable",),
                )
            finally:
                request_timings.reset(token)
            ordered_cost = sorted(
                config["models"],
                key=lambda tier: (
                    config["models"][tier]["input_per_million"]
                    + config["models"][tier]["output_per_million"],
                    config["models"][tier]["id"],
                ),
            )
            classification.append(
                {
                    "task_id": row["task_id"],
                    "category": row["category"],
                    "split": row["split"],
                    "distribution": asdict(result.distribution)
                    if result.distribution
                    else None,
                    "confidence": result.distribution.confidence
                    if result.distribution
                    else None,
                    "selected_tier": selection[0]
                    if len(ordered_cost) == 2
                    else ordered_cost[0],
                    "selected_model": config["models"][
                        selection[0] if len(ordered_cost) == 2 else ordered_cost[0]
                    ]["id"],
                    "lowest_cost_tier": ordered_cost[0],
                    "abstained": result.strong_probability is None,
                    "reason": "routing_fallback"
                    if result.strong_probability is None
                    else "routing_classifier",
                    "local_routing_ms": (time.perf_counter() - start) * 1000,
                    "components_ms": timings,
                    "approved_messages": [
                        asdict(msg) for msg in result.sanitized.messages
                    ],
                    "prompt_chars": sum(
                        len(message.content) for message in request.messages
                    ),
                }
            )
            await vault.clear(context)
        privacy_checks = []
        for row in privacy:
            request = request_for(row)
            expected = row["fragments"]
            literal_chars = detected_chars = detected_entities = type_correct = 0
            target_count = over_redacted = nonsensitive = 0
            for message in request.messages:
                spans = merge_spans(
                    message.content, await detector.detect(message.content)
                )
                predicted = {i for s in spans for i in range(s.start, s.end)}
                targets = {
                    (match.start(), match.end())
                    for value in expected
                    for match in re.finditer(re.escape(value), message.content)
                }
                labeled = {i for start, end in targets for i in range(start, end)}
                target_count += len(targets)
                literal_chars += len(labeled)
                detected_chars += len(predicted & labeled)
                nonsensitive += len(message.content) - len(labeled)
                over_redacted += len(predicted - labeled)
                for start, end in targets:
                    exact = [
                        span for span in spans if (span.start, span.end) == (start, end)
                    ]
                    detected_entities += bool(exact)
                    type_correct += any(
                        PrivacyProcessor._canonical(row["entity_type"])
                        in {
                            PrivacyProcessor._canonical(label)
                            for label in s.categories | {s.entity_type}
                        }
                        for s in exact
                    )
            result = {
                "task_id": row["task_id"],
                "category": row["category"],
                "detected_chars": detected_chars,
                "labeled_chars": literal_chars,
                "exact_entities": detected_entities,
                "typed_entities": type_correct,
                "labeled_spans": target_count,
                "over_redacted_chars": over_redacted,
                "non_sensitive_chars": nonsensitive,
                "variants": {},
                "cross_message_entity": row["category"] == "cross_message",
            }
            for variant in ("redact", "tokenize"):
                context = RequestContext(f"{row['task_id']}-{variant}", "phase2")
                start = time.perf_counter()
                prepared = await processor.sanitize(context, request, policy(variant))
                body = "\n".join(message.content for message in prepared.messages)
                tokens = PLACEHOLDER.findall(body)
                cross_request = [
                    token
                    for token in set(tokens)
                    if await restore_response(
                        RequestContext("different", "phase2"), token, vault
                    )
                    != token
                ]
                result["variants"][variant] = {
                    "local_ms": (time.perf_counter() - start) * 1000,
                    "exposed_fragment_indexes": [
                        i for i, value in enumerate(expected) if value in body
                    ],
                    "placeholders": len(tokens),
                    "unique_placeholders": len(set(tokens)),
                    "cross_request_restorations": len(cross_request),
                }
                await vault.clear(context)
            privacy_checks.append(result)
        elapsed = time.perf_counter() - started
        write_json(
            output / "local.json",
            {
                "classifier": classification,
                "privacy": privacy_checks,
                "startup_ms": startup_ms,
                "process_cpu_seconds": time.process_time() - cpu_before,
                "wall_seconds": elapsed,
                "rss_before_bytes": memory_before,
                "rss_after_bytes": proc.memory_info().rss,
                "jobs_sequential": True,
                "profile": {
                    "analysis_workers": 2,
                    "onnx_threads_per_model": 1,
                    "strong_threshold": 0.3,
                    "confidence_threshold": 0.5,
                },
            },
        )
    finally:
        executor.shutdown(wait=True, cancel_futures=True)


def scored_outcomes(routes, records):
    by_id = {row["task_id"]: row for row in routes}
    return [
        item | grade(by_id[item["task_id"]], item["content"])
        for item in records
        if item["stage"] == "routing" and item["complete"]
    ]


def pair_outcomes(scored, classifiers):
    outcomes = {}
    for row in scored:
        outcomes.setdefault(row["task_id"], {})[row["tier"]] = row
    result = []
    for item in classifiers:
        pair = outcomes.get(item["task_id"], {})
        if (
            {"efficient", "capable"} <= pair.keys()
            and pair["efficient"]["outbound_messages"]
            == pair["capable"]["outbound_messages"]
            and pair["efficient"]["outbound_messages"] == item["approved_messages"]
        ):
            result.append(item | pair)
    return result


def routing_metrics(pairs, choice):
    selections = [(pair, choice(pair)) for pair in pairs]
    n = len(selections)
    chosen = [pair[tier] for pair, tier in selections if tier is not None]
    successful = sum(item["passed"] for item in chosen)
    costed = [
        item["estimated_cost_usd"]
        for item in chosen
        if item["estimated_cost_usd"] is not None
    ]
    total_cost = sum(costed) if n and len(costed) == len(chosen) else None
    efficient = sum(tier == "efficient" for _, tier in selections)
    capable = sum(tier == "capable" for _, tier in selections)
    return {
        "n": n,
        "success": rate(successful, n),
        "mean_quality": sum(item["quality_score"] for item in chosen) / n
        if n
        else None,
        "cost": total_cost,
        "known_cost": sum(costed) if costed else None,
        "cost_coverage": rate(len(costed), len(chosen)),
        "cost_per_success": total_cost / successful
        if total_cost is not None and successful
        else None,
        "efficient": rate(efficient, n),
        "capable": rate(capable, n),
        "incorrect_efficient": rate(
            sum(
                tier == "efficient"
                and not pair["efficient"]["passed"]
                and pair["capable"]["passed"]
                for pair, tier in selections
            ),
            efficient,
        ),
        "unnecessary_capable": rate(
            sum(
                tier == "capable"
                and pair["efficient"]["passed"]
                and pair["efficient"]["estimated_cost_usd"] is not None
                and pair["capable"]["estimated_cost_usd"] is not None
                and pair["efficient"]["estimated_cost_usd"]
                < pair["capable"]["estimated_cost_usd"]
                for pair, tier in selections
            ),
            capable,
        ),
    }


def oracle(pair):
    passed = [tier for tier in ("efficient", "capable") if pair[tier]["passed"]]
    if not passed:
        return None
    if len(passed) == 1:
        return passed[0]
    if any(pair[tier]["estimated_cost_usd"] is None for tier in passed):
        # Success is known but the cheaper answer cannot be established.
        return next(tier for tier in passed if pair[tier]["estimated_cost_usd"] is None)
    return min(passed, key=lambda tier: pair[tier]["estimated_cost_usd"])


async def calibrate(by_split, grid):
    # Split arguments are independent: build selection exclusively from calibration.
    calibration = by_split["calibration"]
    if not calibration:
        return None

    async def evaluate(strong, confidence, pairs):
        switchyard = SwitchyardRouter(strong)
        selected = {}
        for pair in pairs:
            distribution = pair["distribution"]
            score = (
                distribution["strong"]
                if distribution and max(distribution.values()) >= confidence
                else None
            )
            selected[pair["task_id"]] = (
                await switchyard.order(
                    InferenceRequest(
                        "auto",
                        tuple(
                            Message(**message) for message in pair["approved_messages"]
                        ),
                    ),
                    score,
                    ("efficient",),
                    ("capable",),
                )
            )[0]
        return routing_metrics(pairs, lambda pair: selected[pair["task_id"]])

    candidates = []
    for strong, confidence in itertools.product(
        grid["strong_thresholds"], grid["confidence_thresholds"]
    ):
        stats = await evaluate(strong, confidence, calibration)
        candidates.append({"strong": strong, "confidence": confidence, **stats})
    best = min(
        candidates,
        key=lambda item: (
            -item["success"]["count"],
            -item["mean_quality"],
            item["incorrect_efficient"]["count"],
            item["cost"] is None,
            item["cost"] or 0,
            abs(item["strong"] - 0.3),
            abs(item["confidence"] - 0.5),
        ),
    )
    locked = best["strong"], best["confidence"]
    return {
        "selected": best,
        "grid_calibration_only": candidates,
        "validation": await evaluate(*locked, by_split["validation"]),
        "held_out_test": await evaluate(*locked, by_split["test"]),
        "default": {
            split: routing_metrics(pairs, lambda pair: pair["selected_tier"])
            for split, pairs in by_split.items()
        },
    }


def privacy_outcomes(rows, records):
    examples = {row["task_id"]: row for row in rows}
    measurements = []
    for record in records:
        if record["stage"] != "privacy" or not record["complete"]:
            continue
        row = examples[record["task_id"]]
        original = record["variant"] == "original"
        raw = record["provider_output"]
        payload = "\n".join(item["content"] for item in record["outbound_messages"])
        placeholders = set(PLACEHOLDER.findall(payload))
        returned = set(PLACEHOLDER.findall(raw))
        restored = record["content"]
        expected = row["expected_answer"]
        representative = row["fragments"][0]
        relevant = set()
        if record["variant"] == "tokenize":
            # Match the surrounding exact source context to identify target
            # placeholders without inferring private vault values from the reply.
            for source, outbound in zip(
                row["messages"], record["outbound_messages"], strict=True
            ):
                if representative not in source["content"]:
                    continue
                prefix, _, suffix = source["content"].partition(representative)
                content = outbound["content"]
                if content.startswith(prefix) and (
                    not suffix or content.endswith(suffix)
                ):
                    section = content[
                        len(prefix) : len(content) - len(suffix)
                        if suffix
                        else len(content)
                    ]
                    relevant.update(PLACEHOLDER.findall(section))
        token = next(iter(relevant)) if len(relevant) == 1 else None
        if token is not None:
            target = (
                {
                    key: value.replace(representative, token)
                    for key, value in expected.items()
                }
                if isinstance(expected, dict)
                else expected.replace(representative, token)
            )
        else:
            target = expected
        # Compare exact text only when all placeholders in the returned text
        # correspond to the one labeled entity mapped above.
        can_verify_restore = token is not None and returned == {token}
        restore_count = raw.count(token) if can_verify_restore else 0
        exact_restore = (
            raw.replace(token, representative) == restored
            if can_verify_restore
            else None
        )
        measurements.append(
            {
                "task_id": row["task_id"],
                "variant": record["variant"],
                "raw_quality": grade(row, raw, target),
                "original_value_quality": grade(row, raw),
                "reconstructed_quality": grade(row, restored)
                if record["variant"] == "tokenize"
                else None,
                "input_tokens": (record["usage"] or {}).get("input_tokens"),
                "output_tokens": (record["usage"] or {}).get("output_tokens"),
                "cost": record["estimated_cost_usd"],
                "processing_ms": record["gateway_pre_provider_ms"],
                "exposed_fragment_indexes": [
                    i for i, value in enumerate(row["fragments"]) if value in payload
                ],
                "intentional_original_exposure": original,
                "provider_placeholders_preserved": rate(
                    len(placeholders & returned), len(placeholders)
                ),
                "expected_placeholders_preserved": rate(
                    len(relevant & returned), len(relevant)
                ),
                "unexpected_placeholders": len(returned - placeholders),
                "unresolved_after_reconstruction": len(PLACEHOLDER.findall(restored)),
                "verifiable_returned_placeholders": restore_count,
                "exact_restoration": exact_restore,
            }
        )
    return measurements


def group(rows, key):
    result = {}
    for row in rows:
        result.setdefault(row[key], []).append(row)
    return result


def model_metrics(scored):
    return {
        tier: {
            "success": rate(sum(row["passed"] for row in rows), len(rows)),
            "quality_mean": statistics.mean(row["quality_score"] for row in rows),
            "latency": summary([row["latency_ms"] for row in rows]),
            "known_cost_usd": sum(row["known_estimated_cost_usd"] for row in rows),
            "cost_coverage": rate(
                sum(row["estimated_cost_usd"] is not None for row in rows), len(rows)
            ),
        }
        for tier, rows in group(scored, "tier").items()
    }


def correlations(pairs):
    samples = [row for row in pairs if row["distribution"]]
    targets = {
        "efficient_success": lambda row: float(row["efficient"]["passed"]),
        "capable_success": lambda row: float(row["capable"]["passed"]),
        "capable_advantage": lambda row: (
            row["capable"]["quality_score"] - row["efficient"]["quality_score"]
        ),
        "prompt_chars": lambda row: row["prompt_chars"],
        "efficient_cost": lambda row: row["efficient"]["estimated_cost_usd"],
        "capable_cost": lambda row: row["capable"]["estimated_cost_usd"],
    }
    result = {}
    for key, metric in targets.items():
        points = [
            (row["distribution"]["strong"], metric(row))
            for row in samples
            if metric(row) is not None
        ]
        try:
            value = (
                statistics.correlation(*zip(*points, strict=True))
                if len(points) >= 2
                else None
            )
        except statistics.StatisticsError:
            value = None
        result[key] = {"pearson_r": value, "n": len(points)}
    result["strong_by_category"] = {
        category: {
            "mean": statistics.mean(row["distribution"]["strong"] for row in rows),
            "n": len(rows),
        }
        for category, rows in group(samples, "category").items()
    }
    return result


def privacy_deltas(privacy):
    by_task = group(privacy, "task_id")
    results = {}
    for task, rows in by_task.items():
        by_variant = {row["variant"]: row for row in rows}
        original = by_variant.get("original")
        if original is None:
            continue
        for variant in ("redact", "tokenize"):
            item = by_variant.get(variant)
            if item is None:
                continue
            score = item["reconstructed_quality"] or item["raw_quality"]
            changes = {
                key: item[key] - original[key]
                if item[key] is not None and original[key] is not None
                else None
                for key in ("input_tokens", "output_tokens", "cost", "processing_ms")
            }
            results.setdefault(task, {})[variant] = changes | {
                "quality_difference": score["quality_score"]
                - original["raw_quality"]["quality_score"],
                "success_difference": int(score["passed"])
                - int(original["raw_quality"]["passed"]),
                "format_preserved": score["format_valid"],
            }
    return results


def summarize(output, config, routes, privacy, records, attempts, scope):
    local_path = output / "local.json"
    local = (
        json.loads(local_path.read_bytes())
        if local_path.exists()
        else {"classifier": [], "privacy": []}
    )
    scored = scored_outcomes(routes, records)
    pairs = pair_outcomes(scored, local["classifier"])
    selections = {
        "always_capable": lambda _: "capable",
        "always_efficient": lambda _: "efficient",
        "aegis": lambda pair: pair["selected_tier"],
        "lowest_cost": lambda pair: pair["lowest_cost_tier"],
        "oracle": oracle,
    }
    strategies = {
        name: routing_metrics(pairs, choice) for name, choice in selections.items()
    }
    cost_pairs = [
        pair
        for pair in pairs
        if all(
            pair[tier]["estimated_cost_usd"] is not None
            for tier in ("efficient", "capable")
        )
    ]
    matched_cost_strategies = {
        name: routing_metrics(cost_pairs, choice) for name, choice in selections.items()
    }
    baseline = strategies["always_capable"]
    for item in strategies.values():
        item["difference_quality"] = (
            item["mean_quality"] - baseline["mean_quality"] if pairs else None
        )
        item["cost_savings_percent"] = (
            (baseline["cost"] - item["cost"]) / baseline["cost"] * 100
            if baseline["cost"] and item["cost"] is not None
            else None
        )
    by_split = {
        split: [pair for pair in pairs if pair["split"] == split]
        for split in ("calibration", "validation", "test")
    }
    calibration = asyncio.run(calibrate(by_split, config["calibration"]))
    privacy_metrics = privacy_outcomes(privacy, records)
    latencies = [
        row for row in records if row["stage"] == "latency" and row["complete"]
    ]
    matched = []
    for task_id, items in group(latencies, "task_id").items():
        if len(items) == 2 and items[0]["direct"] != items[1]["direct"]:
            direct, gateway = sorted(items, key=lambda item: not item["direct"])
            if (
                direct["outbound_messages"] != gateway["outbound_messages"]
                or direct["provider_model"] != gateway["provider_model"]
                or direct["stream"] != gateway["stream"]
                or (
                    direct.get("reported_model")
                    and gateway.get("reported_model")
                    and direct["reported_model"] != gateway["reported_model"]
                )
            ):
                continue
            difference = gateway["latency_ms"] - direct["latency_ms"]
            matched.append(
                {
                    "task_id": task_id,
                    "prompt_class": gateway["prompt_class"],
                    "stream": gateway["stream"],
                    "gateway_ms": gateway["latency_ms"],
                    "direct_ms": direct["latency_ms"],
                    "delta_ms": difference,
                    "components": gateway.get("components_ms"),
                    "first_visible_ms": gateway.get("first_visible_ms"),
                    "gateway_ttft_ms": gateway.get("provider_ttft_ms"),
                    "direct_ttft_ms": direct.get("provider_ttft_ms"),
                }
            )
    consistency = []
    tasks = {item["task_id"]: item for item in routes + privacy}
    for (task_id, model), items in group(
        [
            row | {"group": (row["task_id"], row["model"])}
            for row in records
            if row["stage"] == "consistency" and row["complete"]
        ],
        "group",
    ).items():
        if len(items) < 2:
            continue
        grades = [grade(tasks[task_id], item["content"]) for item in items]
        consistency.append(
            {
                "task_id": task_id,
                "model": model,
                "n": len(items),
                "correctness": [g["passed"] for g in grades],
                "quality": [g["quality_score"] for g in grades],
                "format_valid": [g["format_valid"] for g in grades],
                "distinct_outputs": len({item["content"] for item in items}),
                "output_tokens": [
                    (item["usage"] or {}).get("output_tokens") for item in items
                ],
                "latency_ms": [item["latency_ms"] for item in items],
                "placeholder_preservation": [
                    rate(
                        len(s & set(PLACEHOLDER.findall(item["provider_output"]))),
                        len(s),
                    )
                    for item in items
                    for s in [
                        {
                            token
                            for msg in item["outbound_messages"]
                            for token in PLACEHOLDER.findall(msg["content"])
                        }
                    ]
                ],
            }
        )
    outcome_counts = [
        {
            "efficient_passed": efficient,
            "capable_passed": capable,
            **rate(
                sum(
                    pair["efficient"]["passed"] == efficient
                    and pair["capable"]["passed"] == capable
                    for pair in pairs
                ),
                len(pairs),
            ),
        }
        for efficient, capable in itertools.product((True, False), repeat=2)
    ]
    attempt_prices = {item["id"]: item for item in config["models"].values()}
    from benchmarks.runners.phase2_data import estimated_cost
    from benchmarks.runners.phase2_live import parse_ledger_usage

    priced = [
        estimated_cost(parse_ledger_usage(row["usage"]), attempt_prices[row["model"]])
        for row in attempts
        if row["model"] in attempt_prices
    ]
    result = {
        "report_scope": scope,
        "outcomes": scored,
        "smoke": [smoke_result(row) for row in records if row["stage"] == "smoke"],
        "strategies": strategies,
        "matched_cost_strategies": matched_cost_strategies,
        "joint_outcomes": outcome_counts,
        "model_metrics": model_metrics(scored),
        "score_correlations": correlations(pairs),
        "per_category": {
            category: {
                name: routing_metrics(items, choice)
                for name, choice in selections.items()
            }
            for category, items in group(pairs, "category").items()
        },
        "classifier": pairs,
        "abstention": rate(sum(item["abstained"] for item in pairs), len(pairs)),
        "routing_fallback": rate(
            sum(item["reason"] == "routing_fallback" for item in pairs), len(pairs)
        ),
        "lowest_cost_same_as_efficient": all(
            item["lowest_cost_tier"] == "efficient" for item in pairs
        )
        if pairs
        else None,
        "calibration": calibration,
        "privacy": privacy_metrics,
        "privacy_deltas": privacy_deltas(privacy_metrics),
        "local_privacy": local["privacy"],
        "matched_latency": matched,
        "matched_delta_summary": summary([item["delta_ms"] for item in matched]),
        "matched_gateway_latency": summary([item["gateway_ms"] for item in matched]),
        "matched_direct_latency": summary([item["direct_ms"] for item in matched]),
        "matched_short_delta": summary(
            [item["delta_ms"] for item in matched if item["prompt_class"] == "short"]
        ),
        "latency_success": rate(
            len(latencies), sum(row["stage"] == "latency" for row in records)
        ),
        "response_consistency": consistency,
        "latency_profiles": latency_profiles(records),
        "attempts": len(attempts),
        "attempt_states": {
            state: len(items) for state, items in group(attempts, "state").items()
        },
        "retried_attempts": sum(
            len(items) - 1 for items in group(attempts, "result_id").values()
        ),
        "missing_usage_attempts": sum(
            item["usage"] is None
            or any(
                item["usage"].get(key) is None
                for key in ("input_tokens", "output_tokens")
            )
            for item in attempts
        ),
        "actual_expenditure_usd": 0,
        "known_estimated_cost_usd": sum(c for c in priced if c is not None)
        if any(c is not None for c in priced)
        else None,
        "estimated_cost_coverage": rate(
            sum(c is not None for c in priced), len(attempts)
        ),
    }
    write_json(output / "summary.json", result)
    with (output / "routing-strategies.csv").open(
        "w", encoding="utf-8", newline=""
    ) as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "strategy",
                "n",
                "success",
                "quality",
                "estimated_cost_usd",
                "cost_per_success_usd",
            ]
        )
        for name, values in strategies.items():
            writer.writerow(
                [
                    name,
                    values["n"],
                    values["success"]["rate"],
                    values["mean_quality"],
                    values["cost"],
                    values["cost_per_success"],
                ]
            )
    from benchmarks.runners.phase2_charts import plot

    plot(output, result)


def latency_profiles(records):
    groups = group(
        [
            row
            | {
                "profile": f"{'direct' if row['direct'] else 'gateway'}:{row['prompt_class']}"
            }
            for row in records
            if row["stage"] == "latency"
        ],
        "profile",
    )
    profiles = {}
    for name, rows in groups.items():
        completed = [row for row in rows if row["complete"]]
        elapsed = sum(row["latency_ms"] for row in rows)
        profiles[name] = {
            "success": rate(len(completed), len(rows)),
            "failure": rate(len(rows) - len(completed), len(rows)),
            "latency": summary([row["latency_ms"] for row in completed]),
            "provider_ttft": summary(
                [
                    row["provider_ttft_ms"]
                    for row in completed
                    if row.get("provider_ttft_ms") is not None
                ]
            ),
            "user_visible_ttft": summary(
                [
                    row["first_visible_ms"]
                    for row in completed
                    if row.get("first_visible_ms") is not None
                ]
            ),
            "mean_process_cpu_percent_of_one_core": sum(
                row.get("process_cpu_ms", 0) for row in rows
            )
            / elapsed
            * 100
            if elapsed
            else None,
            "max_observed_process_rss_bytes": max(
                (
                    row["process_rss_bytes"]
                    for row in rows
                    if row.get("process_rss_bytes") is not None
                ),
                default=None,
            ),
            "active_service_throughput_per_second": len(completed) * 1000 / elapsed
            if elapsed
            else None,
            "p99_exploratory": len(completed) < 100,
        }
    return profiles


def smoke_result(row):
    output = row.get("content", "").strip()
    if row.get("expected_status") is not None:
        passed = row["control_passed"]
    elif "expected" in row:
        passed = row["complete"] and output.casefold() == row["expected"].casefold()
    else:
        passed = row["complete"] and all(
            phrase in output for phrase in row["expected_contains"]
        )
    return {
        "task_id": row["task_id"],
        "model": row["model"],
        "provider_model": row["provider_model"],
        "attempts": row["attempts"],
        "gateway_status": row.get("gateway_status"),
        "complete": row["complete"],
        "passed": passed,
    }
