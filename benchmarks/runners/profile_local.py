"""Profile the pinned local models and test ONNX session/window alternatives."""

import argparse
import asyncio
import json
import statistics
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import onnxruntime as ort
import psutil

from aegis.adapters.detection import PatternDetector
from aegis.adapters.horizon import HorizonDetector
from aegis.adapters.presidio_detection import PresidioDetector, normalize_with_offsets
from aegis.adapters.tamarillo import TamarilloClassifier
from aegis.application.privacy import merge_spans
from benchmarks.runners.common import metadata, summary, write_json

SHORT = "Please send the summary to the synthetic contact profile@example.invalid."
LONG = "The records show an otherwise ordinary status update. " * 100 + SHORT
NOISY = SHORT.replace("profile@example", "ｐｒｏｆｉｌｅ＠example")
LEVELS = {
    "disable": ort.GraphOptimizationLevel.ORT_DISABLE_ALL,
    "basic": ort.GraphOptimizationLevel.ORT_ENABLE_BASIC,
    "extended": ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED,
    "all": ort.GraphOptimizationLevel.ORT_ENABLE_ALL,
}


def clock():
    return time.perf_counter_ns() / 1e6


def timed(record, stage, call, *args):
    started = clock()
    try:
        return call(*args)
    finally:
        record[stage] = record.get(stage, 0.0) + clock() - started


class SessionProfile:
    def __init__(self, session, record, label):
        self.session = session
        self.record = record
        self.label = label

    def run(self, *args):
        return timed(self.record, self.label, self.session.run, *args)

    def __getattr__(self, name):
        return getattr(self.session, name)


class EncodingProfile:
    def __init__(self, encoding, record, stage):
        self.encoding = encoding
        self.record = record
        self.stage = stage

    @property
    def overflowing(self):
        return timed(self.record, self.stage, lambda: self.encoding.overflowing)

    def __getattr__(self, name):
        return getattr(self.encoding, name)


class TokenizerProfile:
    def __init__(self, tokenizer, record, name):
        self.tokenizer = tokenizer
        self.record = record
        self.name = name

    def encode(self, text):
        encoding = timed(
            self.record, self.name + "_tokenize_ms", self.tokenizer.encode, text
        )
        return EncodingProfile(encoding, self.record, self.name + "_window_access_ms")


def inputs(windows, pad_id):
    length = max(len(window.ids) for window in windows)
    ids = np.full((len(windows), length), pad_id, dtype=np.int64)
    mask = np.zeros_like(ids)
    for row, window in enumerate(windows):
        ids[row, : len(window.ids)] = window.ids
        mask[row, : len(window.ids)] = window.attention_mask
    return {"input_ids": ids, "attention_mask": mask}


def batch_experiment(horizon, repetitions):
    session = horizon._session
    info = {
        node.name: node.shape
        for node in [*session.get_inputs(), *session.get_outputs()]
    }
    if any(isinstance(node.shape[0], int) for node in session.get_inputs()):
        return {"signatures": info, "supported": False, "reason": "static input batch"}
    pad_id = json.loads(Path("models/horizon/config.json").read_bytes()).get(
        "pad_token_id"
    )
    if not isinstance(pad_id, int) or horizon._tokenizer.id_to_token(pad_id) is None:
        return {
            "signatures": info,
            "supported": False,
            "reason": "no declared pad token",
        }
    value = "boundary@example.invalid"
    for count in range(499, 513):
        prefix = "Note " * count + "Contact "
        text = prefix + value + ". " + "Record " * 110
        encoding = horizon._tokenizer.encode(text)
        first_end = max(end for _, end in encoding.offsets)
        if len(prefix) < first_end < len(prefix) + len(value):
            break
    else:
        raise RuntimeError("Unable to place the fixture across the real first window")
    windows = [encoding, *encoding.overflowing]
    measurements = {"sequential": [], "batched": []}
    max_deviation = 0.0
    exact_argmax = True
    same_above_threshold = True
    process = psutil.Process()
    try:
        for iteration in range(repetitions):
            results = {}
            for mode in (
                ("sequential", "batched")
                if iteration % 2 == 0
                else ("batched", "sequential")
            ):
                started = clock()
                if mode == "sequential":
                    logits = [
                        session.run(None, inputs([window], pad_id))[0][0]
                        for window in windows
                    ]
                else:
                    batch = session.run(None, inputs(windows, pad_id))[0]
                    logits = [
                        row[: len(window.ids)]
                        for row, window in zip(batch, windows, strict=True)
                    ]
                results[mode] = logits
                memory = process.memory_info()
                measurements[mode].append(
                    {
                        "ms": clock() - started,
                        "rss_after": memory.rss,
                        "process_peak_rss": getattr(memory, "peak_wset", None),
                    }
                )
            for left, right in zip(
                results["sequential"], results["batched"], strict=True
            ):
                max_deviation = max(max_deviation, float(np.max(np.abs(left - right))))
                exact_argmax &= bool(np.array_equal(left.argmax(-1), right.argmax(-1)))
                for threshold in (0.3, 0.5, 0.7, 0.9):
                    a, b = (
                        1 / np.exp(value - value.max(axis=-1, keepdims=True)).sum(-1)
                        >= threshold
                        for value in (left, right)
                    )
                    same_above_threshold &= bool(np.array_equal(a, b))
    except (
        ort.capi.onnxruntime_pybind11_state.Fail,
        ort.capi.onnxruntime_pybind11_state.InvalidArgument,
    ) as exc:
        return {"signatures": info, "supported": False, "reason": type(exc).__name__}
    return {
        "signatures": info,
        "supported": True,
        "tokens_per_window": [len(w.ids) for w in windows],
        "pad_id": pad_id,
        "first_window_crosses_annotated_span": True,
        "sequential_sensitive_characters_covered": len(
            {
                position
                for span in horizon._detect(text)
                for position in range(
                    max(span.start, len(prefix)),
                    min(span.end, len(prefix) + len(value)),
                )
            }
        ),
        "gold_sensitive_characters": len(value),
        "unchanged_offsets": True,
        "max_absolute_logit_difference": max_deviation,
        "same_argmax": exact_argmax,
        "same_threshold_masks": same_above_threshold,
        **{
            mode: {"latency": summary([row["ms"] for row in rows]), "raw": rows}
            for mode, rows in measurements.items()
        },
    }


async def run(args):
    process = psutil.Process()
    session_options = ort.SessionOptions

    def options():
        value = session_options()
        value.graph_optimization_level = LEVELS[args.graph]
        value.enable_cpu_mem_arena = args.arena
        value.enable_mem_pattern = args.memory_pattern
        value.execution_mode = (
            ort.ExecutionMode.ORT_PARALLEL
            if args.inter > 1
            else ort.ExecutionMode.ORT_SEQUENTIAL
        )
        return value

    # Built-in adapters pin inter-op threads. The experiment injects options
    # at session creation without altering the CPU provider or artifact checks.
    inference_session = ort.InferenceSession

    def create_session(path, *, sess_options, providers):
        sess_options.inter_op_num_threads = args.inter
        return inference_session(path, sess_options=sess_options, providers=providers)

    started = clock()
    with (
        patch.object(ort, "SessionOptions", options),
        patch.object(ort, "InferenceSession", create_session),
    ):
        horizon = HorizonDetector(Path("models/horizon"), threads=args.threads)
        tamarillo = TamarilloClassifier(Path("models/tamarillo"), threads=args.threads)
    load_time = clock() - started
    batch = batch_experiment(horizon, args.long_runs) if args.batch else None
    stamps = {}
    for adapter, name in ((horizon, "horizon"), (tamarillo, "tamarillo")):
        adapter._session = SessionProfile(adapter._session, stamps, name + "_onnx_ms")
        adapter._tokenizer = TokenizerProfile(adapter._tokenizer, stamps, name)
    if hasattr(horizon, "_decode"):
        decode = horizon._decode
        horizon._decode = lambda *args: timed(
            stamps, "horizon_decode_ms", decode, *args
        )
        from aegis.adapters.text_normalization import TextView

        normalizer = TextView.normalized
    else:
        normalizer = normalize_with_offsets
    patterns, presidio = PatternDetector(), PresidioDetector()

    observations = {}
    for name, text, count in (
        ("short", SHORT, args.short_runs),
        ("long", LONG, args.long_runs),
        ("noisy", NOISY, args.short_runs),
    ):
        rows = []
        for index in range(count):
            stamps.clear()
            ner = timed(stamps, "horizon_total_ms", horizon._detect, text)
            timed(stamps, "tamarillo_total_ms", tamarillo._classify, text)
            regex = timed(stamps, "regex_ms", patterns._detect, text)
            pres = timed(stamps, "presidio_ms", presidio._detect, text)
            timed(stamps, "normalization_ms", normalizer, text)
            timed(stamps, "merge_ms", merge_spans, text, ner + regex + pres)
            stamps["horizon_decode_and_inputs_ms"] = stamps["horizon_total_ms"] - sum(
                stamps.get("horizon_" + part + "_ms", 0)
                for part in ("tokenize", "window_access", "onnx")
            )
            rows.append(
                {"iteration": index, **stamps, "rss": process.memory_info().rss}
            )
        observations[name] = {
            "first_ms": rows[0],
            "warm": {
                key: summary([row[key] for row in rows[1:]])
                for key in rows[0]
                if key.endswith("_ms")
            },
            "raw": rows,
        }

    config = vars(args).copy()
    del config["output"]
    write_json(
        args.output,
        {
            "environment": metadata(),
            "config": config,
            "startup_ms": load_time,
            "median_warm_rss_bytes": statistics.median(
                row["rss"]
                for group in observations.values()
                for row in group["raw"][1:]
            ),
            "profiles": observations,
            "batch": batch,
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--inter", type=int, default=1)
    parser.add_argument("--graph", choices=tuple(LEVELS), default="all")
    parser.add_argument("--short-runs", type=int, default=18)
    parser.add_argument("--long-runs", type=int, default=4)
    parser.add_argument("--batch", action="store_true")
    parser.add_argument("--arena", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--memory-pattern", action=argparse.BooleanOptionalAction, default=True
    )
    args = parser.parse_args()
    if min(args.threads, args.inter) < 1 or min(args.short_runs, args.long_runs) < 2:
        parser.error(
            "thread counts must be positive, with at least two runs per workload"
        )
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
