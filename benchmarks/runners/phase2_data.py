"""Frozen dataset validation, deterministic graders and cost accounting."""

import hashlib
import json
import math
import random
import re
from fractions import Fraction
from pathlib import Path

from benchmarks.runners.common import SEED

DATASETS = Path("benchmarks/datasets")
VERSION = "phase2-v1"
GRADERS = {"exact_match", "fields", "number", "rubric"}


def stable_id(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def load_dataset(path):
    data = path.read_bytes()
    # Canonical JSON hashing ignores line endings while pinning all values and ordering.
    rows = json.loads(data)
    manifest = json.loads(path.with_suffix(".sha256.json").read_text(encoding="utf-8"))
    digest = stable_id(rows)
    if digest != manifest["canonical_sha256"]:
        raise ValueError(f"Frozen dataset content mismatch: {path.name}")
    ids = set()
    prompts = set()
    for row in rows:
        normalized = " ".join(
            re.sub(r"\W+", " ", message["content"].casefold()).strip()
            for message in row["messages"]
        )
        if (
            row["task_id"] in ids
            or normalized in prompts
            or row["split"] not in {"calibration", "validation", "test"}
            or row["grading_method"] not in GRADERS
            or not row["source"]
            or not row["messages"]
            or any(
                item["role"] not in {"user", "assistant", "system"}
                or not item["content"]
                for item in row["messages"]
            )
        ):
            raise ValueError(f"Invalid or duplicate dataset row: {row['task_id']}")
        ids.add(row["task_id"])
        prompts.add(normalized)
    return rows, digest


def sample(rows, count):
    if not 0 <= count <= len(rows):
        raise ValueError("Requested sample count exceeds the frozen dataset")
    if count == len(rows):
        return rows
    # Round-robin strata preserves representation as long as the sample permits.
    buckets = {}
    for row in sorted(rows, key=lambda row: row["task_id"]):
        buckets.setdefault((row["split"], row["category"]), []).append(row)
    rng = random.Random(SEED)
    for bucket in buckets.values():
        rng.shuffle(bucket)
    buckets = list(buckets.values())
    rng.shuffle(buckets)
    sampled = []
    while len(sampled) < count:
        for bucket in buckets:
            if bucket:
                sampled.append(bucket.pop())
            if len(sampled) == count:
                break
    return sampled


def strict_object(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate JSON key")
    return result


def reject_constant(_):
    raise ValueError("Nonstandard JSON constant")


def grade(row, text, expected=None):
    if expected is None:
        expected = row["expected_answer"]
    method = row["grading_method"]
    text = text.strip()
    metrics = {}
    valid_format = bool(text)
    if method == "fields":
        try:
            value = json.loads(
                text, object_pairs_hook=strict_object, parse_constant=reject_constant
            )
            # Overflow to infinity is possible even in standard JSON numbers.
            stable_id(value)
        except ValueError:
            value = None
        if not isinstance(value, dict):
            value = {}
        # Exact typed values, required fields, and no extra keys (closed schema).
        correct = sum(
            key in value and stable_id(value[key]) == stable_id(target)
            for key, target in expected.items()
        )
        precision = correct / len(value) if value else 0.0
        recall = correct / len(expected)
        score = 2 * precision * recall / (precision + recall) if correct else 0.0
        valid_format = value.keys() == expected.keys() and all(
            type(value[key]) is type(target) for key, target in expected.items()
        )
        metrics = {
            "field_precision": precision,
            "field_recall": recall,
            "field_f1": score,
        }
    elif method == "number":
        try:
            score = float(
                math.isclose(
                    float(Fraction(text)), expected, rel_tol=1e-9, abs_tol=1e-9
                )
            )
        except (ValueError, OverflowError, ZeroDivisionError):
            score, valid_format = 0.0, False
    elif method == "rubric":
        score = sum(phrase.casefold() in text.casefold() for phrase in expected) / len(
            expected
        )
        valid_format = bool(text) and len(re.split(r"[.!?]\s+", text)) == 1
        metrics = {"requires_manual_factuality_review": True}
    else:
        score = float(
            text == str(expected)
            if row.get("task_id", "").startswith("privacy_")
            else text.casefold() == str(expected).casefold()
        )
    return {
        "quality_score": score,
        "passed": score == 1.0 and valid_format,
        "format_valid": valid_format,
        **metrics,
    }


def estimated_cost(usage, pricing):
    """Price standard text inference including the observed Gemini thinking gap."""
    from aegis.adapters.gemini_provider import normalize_gemini_usage

    usage = normalize_gemini_usage(usage)
    if usage is None or usage.input_tokens is None or usage.output_tokens is None:
        return None
    cached = usage.cached_input_tokens or 0
    cached_price = pricing.get("cached_input_per_million")
    if cached > usage.input_tokens or (cached and cached_price is None):
        return None
    return (
        (usage.input_tokens - cached) * pricing["input_per_million"]
        + cached * (cached_price or 0)
        + usage.output_tokens * pricing["output_per_million"]
    ) / 1_000_000
