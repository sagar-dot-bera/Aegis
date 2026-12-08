"""Shared, content-free experiment metadata and reporting helpers."""

import hashlib
import json
import os
import platform
import random
import statistics
from datetime import UTC, datetime
from pathlib import Path

import onnxruntime
from tokenizers import Tokenizer

from aegis.adapters.horizon import CHECKSUMS as HORIZON_CHECKSUMS
from aegis.adapters.horizon import REVISION as HORIZON_REVISION
from aegis.adapters.tamarillo import CHECKSUMS as TAMARILLO_CHECKSUMS
from aegis.adapters.tamarillo import REVISION as TAMARILLO_REVISION

SEED = 20261208


def summary(samples):
    if not samples:
        return None
    ordered = sorted(samples)
    results = {"mean_ms": statistics.mean(ordered)}
    for name, percentile in (("p50", 0.5), ("p95", 0.95), ("p99", 0.99)):
        index = (len(ordered) - 1) * percentile
        lower = int(index)
        upper = min(lower + 1, len(ordered) - 1)
        results[f"{name}_ms"] = ordered[lower] + (ordered[upper] - ordered[lower]) * (
            index - lower
        )
    return results


def write_json(path: Path, payload) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = (
        json.dumps(payload, ensure_ascii=True, indent=2, allow_nan=False) + "\n"
    ).encode()
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def metadata():
    import psutil

    return {
        "utc": datetime.now(UTC).isoformat(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "logical_cpus": os.cpu_count(),
        "physical_cpus": psutil.cpu_count(logical=False),
        "system_ram_bytes": psutil.virtual_memory().total,
        "python": platform.python_version(),
        "onnxruntime": onnxruntime.__version__,
        "execution_provider": "CPUExecutionProvider",
        "horizon": {"revision": HORIZON_REVISION, "artifact_sha256": HORIZON_CHECKSUMS},
        "tamarillo": {
            "revision": TAMARILLO_REVISION,
            "artifact_sha256": TAMARILLO_CHECKSUMS,
        },
        "seed": SEED,
    }


def tokenizer(directory: Path):
    result = Tokenizer.from_file(str(directory / "tokenizer.json"))
    result.no_truncation()
    return result


def ordered_corpus(rows):
    shuffled = list(rows)
    random.Random(SEED).shuffle(shuffled)
    return shuffled


def ratio(count, total):
    return count / total if total else 0.0


def prf(tp, fp, fn):
    precision, recall = ratio(tp, tp + fp), ratio(tp, tp + fn)
    return {
        "precision": precision,
        "recall": recall,
        "f1": ratio(2 * precision * recall, precision + recall),
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }
