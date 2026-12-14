"""Frozen contextual privacy cases and real-model repeated-history cache trial."""

import argparse
import asyncio
import json
import time
from pathlib import Path

from aegis.adapters.bounded_executor import BoundedExecutor
from aegis.adapters.contextual_detection import ContextualDetector
from aegis.adapters.horizon import REVISION as HORIZON_REVISION
from aegis.adapters.horizon import HorizonDetector
from aegis.adapters.hybrid_detection import HybridDetector
from aegis.adapters.tamarillo import REVISION as TAMARILLO_REVISION
from aegis.adapters.tamarillo import TamarilloClassifier
from aegis.adapters.vault import MemoryVault
from aegis.application.analysis_cache import AnalysisCache
from aegis.application.parallel_analysis import ParallelAnalysis
from aegis.application.privacy import PrivacyProcessor, _combine_contextual, merge_spans
from aegis.application.telemetry import Telemetry
from aegis.application.timing import request_timings
from aegis.domain.contracts import InferenceRequest, Message, RequestContext
from benchmarks.datasets.privacy.phase4 import build
from benchmarks.runners.common import metadata, prf, ratio, summary, write_json
from benchmarks.runners.phase2_analysis import policy
from benchmarks.runners.phase4_complexity import fingerprint


def characters(spans):
    return {(i, char) for i, start, end in spans for char in range(start, end)}


def score(expected, actual):
    return prf(len(expected & actual), len(actual - expected), len(expected - actual))


class ObservedDetector:
    def __init__(self, detector):
        self.detector = detector
        self.calls = 0
        self.spans = []

    async def detect(self, text):
        self.calls += 1
        spans = await self.detector.detect(text)
        self.spans.append(merge_spans(text, spans))
        return spans


async def contextual_trial(items, detector, boundary):
    observed = ObservedDetector(detector)
    contextual = ContextualDetector(boundary).detect if boundary else None
    processor = PrivacyProcessor((observed,), MemoryVault(), contextual=contextual)
    results = []
    for item in items:
        request = InferenceRequest(
            "bench", tuple(Message(*entry) for entry in item["messages"])
        )
        observed.spans.clear()
        timings = {}
        token = request_timings.set(timings)
        started = time.perf_counter()
        try:
            prepared = await processor.prepare(
                RequestContext(item["id"], "bench"), request, policy("redact")
            )
        finally:
            request_timings.reset(token)
        elapsed = (time.perf_counter() - started) * 1000
        combined = (
            _combine_contextual(
                request.messages, observed.spans, contextual(request.messages)
            )
            if contextual
            else observed.spans
        )
        spans = {
            (i, span.start, span.end): span.categories | {span.entity_type}
            for i, per_message in enumerate(combined)
            for span in per_message
        }
        expected = {(i, a, b): entity for i, a, b, entity in item["targets"]}
        char_score = score(characters(expected), characters(spans))
        residual = [
            index
            for index, (i, a, b, _) in enumerate(item["targets"])
            if request.messages[i].content[a:b] in prepared.request.messages[i].content
        ]
        results.append(
            {
                "id": item["id"],
                "expected_chars": len(characters(expected)),
                "nonsensitive_chars": sum(len(msg.content) for msg in request.messages)
                - len(characters(expected)),
                "characters": char_score,
                "exact_spans": score(expected.keys(), spans.keys()),
                "typed_spans_found": sum(
                    entity in spans.get(key, ()) for key, entity in expected.items()
                ),
                "targets": len(expected),
                "residual_fragment_indices": residual,
                "onnx_calls": int(timings.get("horizon_onnx_ms_count", 0)),
                "ms": elapsed,
                "contextual_ms": timings.get("contextual_detection_ms"),
            }
        )

    def micro(key):
        return prf(
            *(sum(row[key][count] for row in results) for count in ("tp", "fp", "fn"))
        )

    return {
        "characters": micro("characters"),
        "exact_spans": micro("exact_spans"),
        "typed_span_recall": ratio(
            sum(row["typed_spans_found"] for row in results),
            sum(row["targets"] for row in results),
        ),
        "false_positive_char_rate": ratio(
            sum(row["characters"]["fp"] for row in results),
            sum(row["nonsensitive_chars"] for row in results),
        ),
        "fully_exposed_fragments": sum(
            len(row["residual_fragment_indices"]) for row in results
        ),
        "onnx_calls": sum(row["onnx_calls"] for row in results),
        "request_latency": summary([row["ms"] for row in results]),
        "contextual_latency": summary(
            [
                row["contextual_ms"]
                for row in results
                if row["contextual_ms"] is not None
            ]
        ),
        "rows": results,
    }


async def cache_trial(detector, classifier, turns, mode, repeats):
    observed = ObservedDetector(detector)
    telemetry = Telemetry()
    detection_cache = (
        AnalysisCache(
            HORIZON_REVISION,
            4096,
            16_777_216,
            300,
            telemetry=telemetry,
            metric="detection_cache",
        )
        if mode in {"detection", "both"}
        else None
    )
    complexity_cache = (
        AnalysisCache(
            TAMARILLO_REVISION,
            1024,
            4_194_304,
            300,
            telemetry=telemetry,
            metric="complexity_cache",
        )
        if mode in {"complexity", "both"}
        else None
    )
    processor = PrivacyProcessor(
        (observed,), MemoryVault(), detection_cache=detection_cache
    )
    analysis = ParallelAnalysis(
        processor, classifier, cache=complexity_cache, telemetry=telemetry
    )
    history = tuple(
        message
        for i in range(turns - 1)
        for message in (
            Message("user", f"Review entry {i} for sample{i}@example.invalid."),
            Message("assistant", f"Entry {i} was logged."),
        )
    )
    records = {}
    # An identical full request and a growing/current turn are different
    # cache workloads. Preserve both instead of treating history hits as full hits.
    index = 0
    for phase, count in (
        ("cold", 1),
        ("warm_exact", repeats),
        ("warm_changed", repeats),
    ):
        observed.calls = 0
        telemetry.operational.clear()
        samples, lookups = [], []
        onnx = {"horizon": 0, "tamarillo": 0}
        started, cpu = time.perf_counter(), time.process_time()
        for _ in range(count):
            index += 1
            suffix = str(index) if phase == "warm_changed" else "fixed"
            request = InferenceRequest(
                "bench",
                (*history, Message("user", f"List the status for review {suffix}.")),
            )
            timings = {}
            token = request_timings.set(timings)
            before = time.perf_counter()
            try:
                await analysis.analyze(
                    RequestContext(f"case-{index}", "local-benchmark"),
                    request,
                    policy("redact"),
                )
            finally:
                request_timings.reset(token)
            samples.append((time.perf_counter() - before) * 1000)
            lookups.append(timings.get("cache_lookup_ms", 0))
            observed.spans.clear()
            for model in onnx:
                onnx[model] += int(timings.get(f"{model}_onnx_ms_count", 0))
        cpu_pct = (time.process_time() - cpu) / (time.perf_counter() - started) * 100
        counters = dict(telemetry.operational)
        rates = {}
        for cache in ("detection_cache", "complexity_cache"):
            counts = {
                key: counters.get(f"{cache}_{key}_total", 0)
                for key in ("hits", "misses", "evictions")
            }
            lookups_count = counts["hits"] + counts["misses"]
            rates[cache] = {
                key: value / lookups_count if lookups_count else None
                for key, value in counts.items()
            }
        records[phase] = {
            "requests": count,
            "latency": summary(samples),
            "lookup_ms_per_request": summary(lookups),
            "cpu_percent_one_core": cpu_pct,
            "detector_calls": observed.calls,
            "onnx_calls": onnx,
            "cache_event_rates": rates,
            "counters": counters,
        }
    return records


async def run(args):
    items = build()
    manifest = fingerprint(items)
    if manifest != json.loads(args.manifest.read_bytes()):
        raise ValueError("Privacy cohort changed since freeze")
    with BoundedExecutor(2, 16) as executor:
        detector = HybridDetector(
            HorizonDetector(args.models / "horizon", executor=executor),
            executor=executor,
        )
        classifier = TamarilloClassifier(args.models / "tamarillo", executor)
        await detector.detect("A benign warm-up.")
        await classifier.classify_distribution("What is a tree?")
        assert args.repeats >= 1
        contextual = {
            str(boundary): await contextual_trial(items, detector, boundary)
            for boundary in (None, 64, 160, 320)
        }
        write_json(
            args.output / "privacy.json",
            {
                "environment": metadata(),
                "dataset": manifest,
                "external_inference_calls": 0,
                "phase3_comparator": "Same isolated HybridDetector and overlap merge; Phase 4 without context/cache. Phase 3 Horizon differs only by call instrumentation.",
                "boundaries": contextual,
            },
        )
        cache = {}
        for turns in (5, 10, 20, 50):
            cache[str(turns)] = {}
            for mode in ("disabled", "detection", "complexity", "both"):
                print(f"{turns} turns: {mode}", flush=True)
                cache[str(turns)][mode] = await cache_trial(
                    detector, classifier, turns, mode, args.repeats
                )
            write_json(
                args.output / "cache.json",
                {
                    "environment": metadata(),
                    "external_inference_calls": 0,
                    "turns": cache,
                },
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--freeze", action="store_true")
    args = parser.parse_args()
    if args.freeze:
        if args.manifest.exists():
            parser.error("will not replace a frozen dataset manifest")
        write_json(args.manifest, fingerprint(build()))
    else:
        asyncio.run(run(args))


if __name__ == "__main__":
    main()
