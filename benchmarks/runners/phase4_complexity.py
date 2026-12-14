"""Offline Phase 4 calibration and routing replay against pinned CPU Tamarillo."""

import argparse
import asyncio
import gzip
import hashlib
import json
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from statistics import mean, median

from aegis.adapters.bounded_executor import BoundedExecutor
from aegis.adapters.switchyard_router import SwitchyardRouter
from aegis.adapters.tamarillo import TamarilloClassifier
from aegis.application.complexity import (
    ClassificationBudget,
    ClassificationInputSelector,
    ThresholdPolicy,
)
from aegis.application.parallel_analysis import ComplexityDistribution
from aegis.application.routing import estimate_input_tokens
from aegis.application.threshold_router import ThresholdRouter
from aegis.application.timing import request_timings
from aegis.domain.contracts import InferenceRequest, Message
from benchmarks.datasets.routing.phase4 import build as fresh_dataset
from benchmarks.datasets.routing.prepare import build as historical_dataset
from benchmarks.runners.classifier_eval import LABELS, classification
from benchmarks.runners.common import metadata, ratio, summary, tokenizer, write_json

REGIONS = ("hard", "moderate", "easy")
GUARDS = {
    "none": (1.0, 0.0, 1.0),
    "entropy": (0.85, 0.0, 1.0),
    "margin": (1.0, 0.10, 1.0),
    "hard_ceiling": (1.0, 0.0, 0.20),
    "combined": (0.85, 0.10, 0.20),
}
VARIANTS = {
    "legacy": (None, ClassificationBudget()),
    "full_conversation": ("full_conversation", ClassificationBudget()),
    "latest_user": ("latest_user", ClassificationBudget()),
    "latest_user_with_context": ("latest_user_with_context", ClassificationBudget()),
    "head_tail_untrusted": ("head_tail", ClassificationBudget(truncation="head_tail")),
    "head_tail_trusted": (
        "head_tail",
        ClassificationBudget(truncation="head_tail", trust_truncated=True),
    ),
}


def cohorts():
    return {"historical": historical_dataset(), "fresh": fresh_dataset()}


def fingerprint(items):
    data = json.dumps(items, ensure_ascii=True, indent=2).encode() + b"\n"
    return {"rows": len(items), "sha256": hashlib.sha256(data).hexdigest()}


def air(item):
    messages = item["messages"] if "messages" in item else [("user", item["text"])]
    return InferenceRequest("bench", tuple(Message(*message) for message in messages))


async def predict(items, classifier, encoder, variant):
    strategy, budget = VARIANTS[variant]
    selector = ClassificationInputSelector(strategy) if strategy else None
    wall_start, cpu_start = time.perf_counter(), time.process_time()
    rows = []
    for item in items:
        request = air(item)
        timings = {}
        token = request_timings.set(timings)
        started = time.perf_counter()
        try:
            selection = selector.select(request) if selector else None
            text = (
                selection.text
                if selection
                else "\n".join(m.content for m in request.messages)
            )
            dist, truncated = await classifier.classify_bounded(text, budget)
        finally:
            request_timings.reset(token)
        elapsed = (time.perf_counter() - started) * 1000
        actual = len(encoder.encode(text).ids)
        calls = int(timings.get("tamarillo_onnx_ms_count", 0))
        assert calls == (dist is not None)
        assert (actual > budget.tokens) == truncated
        rows.append(
            {
                **{key: item[key] for key in ("id", "label", "family", "split")},
                "language": item.get("language", "en"),
                "variant": variant,
                "tokens": actual,
                "full_approx_tokens": (estimate_input_tokens(request) + 3) // 4,
                "selection_approx_tokens": len(text.encode()) // 4,
                "length_group": "long"
                if actual > 2048
                else "medium"
                if actual > 256
                else "short",
                "truncated": truncated,
                "history_omitted": bool(selection and selection.omitted),
                "ms": elapsed,
                "onnx_calls": calls,
                "onnx_ms": timings.get("tamarillo_onnx_ms", 0),
                "distribution": asdict(dist) if dist else {},
                "difficulty": dist.difficulty_score if dist else None,
                "confidence": dist.confidence if dist else None,
                "margin": dist.margin if dist else None,
                "entropy": dist.entropy if dist else None,
                "predicted": max(LABELS, key=lambda name: getattr(dist, name))
                if dist
                else "oversized",
            }
        )
    cpu = (time.process_time() - cpu_start) / (time.perf_counter() - wall_start) * 100
    return rows, cpu


def grid(rows):
    support = Counter(row["label"] for row in rows)
    results = []
    for guard, (entropy, margin, ceiling) in GUARDS.items():
        for low in range(50):
            for high in range(low + 1, 51):
                tp, predictions = Counter(), Counter()
                efficient = Counter()
                for row in rows:
                    score = row["difficulty"]
                    if score is None:
                        continue
                    region = (
                        "weak"
                        if score < low / 50
                        else "moderate"
                        if score < high / 50
                        else "strong"
                    )
                    label = row["label"]
                    predictions[region] += 1
                    tp[region] += region == label
                    if (
                        region == "weak"
                        and row["entropy"] <= entropy
                        and row["margin"] >= margin
                        and row["distribution"]["strong"] <= ceiling
                    ):
                        efficient[label] += 1
                results.append(
                    {
                        "guard": guard,
                        "low": low / 50,
                        "high": high / 50,
                        "macro_f1": mean(
                            ratio(2 * tp[label], support[label] + predictions[label])
                            for label in LABELS
                        ),
                        "recall": {
                            label: ratio(tp[label], support[label]) for label in LABELS
                        },
                        "incorrect_efficient": ratio(
                            efficient["strong"] + efficient["moderate"],
                            support["strong"] + support["moderate"],
                        ),
                        "easy_efficient": ratio(efficient["weak"], support["weak"]),
                        "hard_under_routing": ratio(
                            efficient["strong"], support["strong"]
                        ),
                        "abstention": ratio(
                            len(rows) - sum(predictions.values()), len(rows)
                        ),
                    }
                )
    return results


def select(results):
    return max(
        (row for row in results if row["incorrect_efficient"] <= 0.10),
        key=lambda row: (
            row["easy_efficient"],
            -row["hard_under_routing"],
            row["macro_f1"],
            row["recall"]["moderate"],
            row["guard"] == "none",
            -row["low"],
            -row["high"],
        ),
    )


def threshold(settings):
    entropy, margin, ceiling = GUARDS[settings["guard"]]
    return ThresholdPolicy(
        low=settings["low"],
        high=settings["high"],
        uncertainty="diagnostic" if settings["guard"] == "none" else "guard",
        max_entropy=entropy,
        min_margin=margin,
        hard_probability_ceiling=ceiling,
    )


async def replay(
    rows, requests, policy=None, *, legacy_cutoff=0.5, bypass=None, constrained=False
):
    router = SwitchyardRouter(0.30) if policy is None else ThresholdRouter(policy)
    result = []
    for row in rows:
        dist = (
            ComplexityDistribution(**row["distribution"])
            if row["distribution"]
            else None
        )
        request = requests[row["id"]]
        # Constrained fixture: one in four requests has just one authorized
        # candidate by construction. This is not a measured deployment mix.
        single = (
            constrained
            and int(hashlib.sha256(row["id"].encode()).hexdigest(), 16) % 4 == 0
        )
        bypassed = False
        if bypass and not single:
            name, limit = bypass
            bypassed = row["full_approx_tokens"] >= limit and (
                name != "conditional" or row["selection_approx_tokens"] >= 2048
            )
        accepted = dist is not None
        region = row["predicted"]
        if single or bypassed:
            tier = "efficient" if single or bypass[0] == "context_aware" else "capable"
            accepted = False
        elif policy is None:
            accepted = dist is not None and dist.confidence >= legacy_cutoff
            score = dist.strong if accepted else None
            tier = (await router.order(request, score, ("efficient",), ("capable",)))[0]
        else:
            tier = (
                await router.order_distribution(
                    request, dist, None, ("efficient",), ("capable",)
                )
            )[0]
            if dist:
                region = LABELS[REGIONS.index(policy.region(dist.difficulty_score))]
        skipped = single or bypassed
        result.append(
            {
                "id": row["id"],
                "predicted": "oversized" if skipped else region,
                "tier": tier,
                "accepted": accepted,
                "bypassed": bypassed,
                "single_candidate": single,
                "ms": None if skipped else row["ms"],
                "onnx_calls": 0 if skipped else row["onnx_calls"],
            }
        )
    return result


def metrics(rows):
    labels = Counter(row["label"] for row in rows)
    efficient = Counter(row["label"] for row in rows if row["tier"] == "efficient")
    classes = classification([{**row, "ms": row["ms"] or 0.0} for row in rows])
    return {
        **{
            key: classes[key]
            for key in (
                "count",
                "accuracy_including_abstentions",
                "macro_f1",
                "by_class",
                "confusion",
            )
        },
        "incorrect_efficient": ratio(
            efficient["strong"] + efficient["moderate"],
            labels["strong"] + labels["moderate"],
        ),
        "easy_efficient": ratio(efficient["weak"], labels["weak"]),
        "hard_under_routing": ratio(efficient["strong"], labels["strong"]),
        "abstention": ratio(
            sum(
                not row["accepted"]
                and not row["bypassed"]
                and not row["single_candidate"]
                for row in rows
            ),
            len(rows),
        ),
        "coverage": ratio(sum(row["accepted"] for row in rows), len(rows)),
        "bypass_rate": ratio(sum(row["bypassed"] for row in rows), len(rows)),
        "skip_rate": ratio(sum(row["single_candidate"] for row in rows), len(rows)),
        "onnx_calls_per_request": ratio(
            sum(row["onnx_calls"] for row in rows), len(rows)
        ),
        "selected_tiers": dict(Counter(row["tier"] for row in rows)),
        "classification_latency": summary(
            [row["ms"] for row in rows if row["ms"] is not None]
        ),
    }


def summarize(rows, decisions, *, slices):
    joined = [{**row, **choice} for row, choice in zip(rows, decisions, strict=True)]
    result = metrics(joined)
    if slices:
        for key in ("family", "language", "length_group"):
            result[f"by_{key}"] = {
                value: metrics([row for row in joined if row[key] == value])
                for value in sorted({row[key] for row in joined})
            }
    return result


async def evaluate(args):
    data = cohorts()
    manifest = {name: fingerprint(items) for name, items in data.items()}
    if manifest != json.loads(args.manifest.read_bytes()):
        raise ValueError("Cohort changed since freeze")
    encoder = tokenizer(args.model_dir)
    with BoundedExecutor(1, 2) as executor:
        classifier = TamarilloClassifier(args.model_dir, executor)
        await classifier.classify_distribution("Name a tree.")
        calibration_items = [
            item for item in data["historical"] if item["split"] == "calibration"
        ]
        calibration, calibration_cpu = await predict(
            calibration_items, classifier, encoder, "legacy"
        )
        search = grid(calibration)
        unguarded = select([row for row in search if row["guard"] == "none"])
        combined = select(search)
        report = {
            "environment": metadata(),
            "datasets": manifest,
            "external_inference_calls": 0,
            "locked": {"unguarded": unguarded, "combined": combined},
            "calibration_cpu_percent_one_core": calibration_cpu,
            "evaluations": {},
        }
        # Persist selected thresholds before running either evaluation cohort.
        write_json(
            args.output / "calibration.json",
            {"datasets": manifest, "locked": report["locked"], "grid": search},
        )
        raw = {"calibration": calibration}
        for name, items in data.items():
            if name == "historical":
                items = [row for row in items if row["split"] == "test"]
            requests = {row["id"]: air(row) for row in items}
            report["evaluations"][name] = evaluation = {}
            raw[name] = {"predictions": {}, "decisions": {}}
            predictions, decisions = raw[name].values()
            for variant in VARIANTS if name == "fresh" else ("legacy",):
                print(f"{name}: {variant}", flush=True)
                predictions[variant], cpu = await predict(
                    items, classifier, encoder, variant
                )
                evaluation.setdefault("prediction_cpu_percent_one_core", {})[
                    variant
                ] = cpu
            experiments = {
                "R0_switchyard": ("legacy", None, {}),
                "R1_hard_no_cutoff": ("legacy", None, {"legacy_cutoff": 0.0}),
                "R2_continuous": ("legacy", threshold(unguarded), {}),
                **{
                    f"R3_{guard}": (
                        "legacy",
                        threshold({**unguarded, "guard": guard}),
                        {},
                    )
                    for guard in GUARDS
                    if guard != "none"
                },
                "R9_best_calibration": ("legacy", threshold(combined), {}),
            }
            if name == "fresh":
                direct = threshold(unguarded)
                experiments.update(
                    {
                        "R4_full_role_framed": ("full_conversation", direct, {}),
                        "R4_latest_user": ("latest_user", direct, {}),
                        "R5_latest_user_with_context": (
                            "latest_user_with_context",
                            direct,
                            {},
                        ),
                        "R6_untrusted": ("head_tail_untrusted", direct, {}),
                        "R6_trusted": ("head_tail_trusted", direct, {}),
                        "R8_constrained_fixture": (
                            "latest_user_with_context",
                            direct,
                            {"constrained": True},
                        ),
                    }
                )
                experiments.update(
                    {
                        f"R7_{policy}_{limit}": (
                            "latest_user_with_context",
                            direct,
                            {"bypass": (policy, limit)},
                        )
                        for policy in ("capable", "context_aware", "conditional")
                        for limit in (2048, 3000, 4000, 6000, 8000)
                    }
                )
            evaluation["arms"] = {}
            for arm, (variant, policy, kwargs) in experiments.items():
                rows = predictions[variant]
                decisions[arm] = await replay(rows, requests, policy, **kwargs)
                evaluation["arms"][arm] = summarize(
                    rows, decisions[arm], slices=name == "fresh"
                )
            baseline = predictions["legacy"]
            # Compare unframed full-request bypass estimate to exact tokenizer counts.
            errors = [row["full_approx_tokens"] - row["tokens"] for row in baseline]
            evaluation["bypass_token_error"] = {
                "mean_signed": mean(errors),
                "mean_absolute": mean(map(abs, errors)),
                "median_absolute": median(map(abs, errors)),
                "at_threshold": {
                    limit: {
                        "false_positive": sum(
                            row["full_approx_tokens"] >= limit > row["tokens"]
                            for row in baseline
                        ),
                        "false_negative": sum(
                            row["tokens"] >= limit > row["full_approx_tokens"]
                            for row in baseline
                        ),
                    }
                    for limit in (2048, 3000, 4000, 6000, 8000)
                },
            }
            write_json(args.output / "complexity.json", report)
            payload = json.dumps(raw, separators=(",", ":"), allow_nan=False).encode()
            (args.output / "complexity-rows.json.gz").write_bytes(
                gzip.compress(payload, mtime=0)
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=Path("models/tamarillo"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--freeze", action="store_true")
    args = parser.parse_args()
    if args.freeze:
        if args.manifest.exists():
            parser.error("will not replace a frozen dataset manifest")
        write_json(
            args.manifest,
            {name: fingerprint(items) for name, items in cohorts().items()},
        )
    else:
        asyncio.run(evaluate(args))


if __name__ == "__main__":
    main()
