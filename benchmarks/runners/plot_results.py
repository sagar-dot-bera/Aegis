"""Render the Phase 1 charts from measured JSON, without network or model calls."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["svg.hashsalt"] = "aegis-offline"
import matplotlib.pyplot as plt

from benchmarks.runners.common import ratio

COLORS = ("#156473", "#d58424", "#5262aa", "#a84162", "#37744f")
MIB = 1024**2


def chart(title, y, *, x=None):
    figure, ax = plt.subplots(figsize=(9, 4.8), layout="constrained")
    ax.set(title=title, ylabel=y, xlabel=x or "")
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)
    return figure, ax


def save(figure, output, name):
    figure.savefig(output / f"{name}.svg", format="svg", metadata={"Date": None})
    plt.close(figure)


def grouped(ax, labels, series, width=0.23):
    for index, (name, values) in enumerate(series):
        offset = (index - (len(series) - 1) / 2) * width
        ax.bar(
            [position + offset for position in range(len(labels))],
            values,
            width=width,
            label=name,
            color=COLORS[index],
        )
    ax.set_xticks(range(len(labels)), labels)
    ax.legend(loc="best")


def category_coverage(raw):
    totals = {}
    for row in raw:
        by_message = {}
        for message, start, end, _ in row["predicted"]:
            by_message.setdefault(message, set()).update(range(start, end))
        for message, start, end, category in row["expected"]:
            hit, size = totals.setdefault(category, [0, 0])
            covered = by_message.get(message, set())
            totals[category] = (
                hit + sum(index in covered for index in range(start, end)),
                size + end - start,
            )
    return {category: ratio(*counts) for category, counts in totals.items()}


def privacy(data, output):
    hybrid = data["test"]["hybrid"]
    coverage = category_coverage(hybrid["raw"])
    categories = sorted(coverage)
    fig, ax = chart("Hybrid detector: held-out results by category", "Score")
    grouped(
        ax,
        categories,
        [
            (
                "Typed exact precision",
                [hybrid["all"]["by_category"][c]["precision"] for c in categories],
            ),
            (
                "Typed exact recall",
                [hybrid["all"]["by_category"][c]["recall"] for c in categories],
            ),
            ("Character coverage of gold", [coverage[c] for c in categories]),
        ],
    )
    ax.set_ylim(0, 1.08)
    ax.tick_params(axis="x", rotation=18)
    save(fig, output, "privacy-categories")

    keys = list(data["test"])
    fig, ax = chart(
        "Privacy pipelines on the same held-out requests", "Character score"
    )
    grouped(
        ax,
        ["Regex", "Presidio + patterns", "Horizon", "Hybrid"],
        [
            (
                name.upper() if name == "f1" else name.capitalize(),
                [data["test"][key]["all"]["character"][name] for key in keys],
            )
            for name in ("precision", "recall", "f1")
        ],
    )
    ax.axhline(0.95, color="#555", linestyle="--", label="Recall target")
    ax.legend()
    ax.set_ylim(0, 1.08)
    save(fig, output, "privacy-pipelines")


def classifier(data, output):
    matrix = data["test"]["confusion"]
    labels = ["strong", "moderate", "weak"]
    predictions = [*labels, "oversized"]
    fig, ax = chart(
        "Tamarillo held-out confusion matrix",
        "Rubric label",
        x="Classifier argmax or abstention",
    )
    ax.grid(False)
    image = ax.imshow(
        [[matrix[truth][pred] for pred in predictions] for truth in labels],
        cmap="Blues",
        aspect="auto",
    )
    ax.set_xticks(range(len(predictions)), predictions)
    ax.set_yticks(range(len(labels)), labels)
    for y, truth in enumerate(labels):
        for x, prediction in enumerate(predictions):
            count = matrix[truth][prediction]
            ax.text(
                x,
                y,
                count,
                ha="center",
                va="center",
                color="white" if count >= 85 else "#152332",
            )
    fig.colorbar(image, ax=ax, label="Held-out prompts")
    save(fig, output, "classifier-confusion")

    fig, ax = chart(
        "Switchyard threshold tradeoffs on calibration",
        "False efficient selection rate",
        x="Strong-score threshold",
    )
    for index, confidence in enumerate(
        sorted({item["min_confidence"] for item in data["calibration_grid"]})
    ):
        rows = sorted(
            (
                item
                for item in data["calibration_grid"]
                if item["min_confidence"] == confidence
            ),
            key=lambda item: item["strong_threshold"],
        )
        ax.plot(
            [row["strong_threshold"] for row in rows],
            [row["incorrect_efficient_rate"] for row in rows],
            "o-",
            color=COLORS[index],
            label=f"Minimum confidence {confidence:g}",
        )
    ax.set_ylim(bottom=0)
    ax.legend()
    save(fig, output, "classifier-thresholds")


def concurrency(runs, output):
    fig, axes = plt.subplots(
        1, len(runs), figsize=(3.2 * len(runs), 4.4), sharey=True, layout="constrained"
    )
    if len(runs) == 1:
        axes = [axes]
    fig.suptitle("Sequential versus concurrent local inference · p50")
    for ax, run in zip(axes, runs, strict=True):
        rows = [row for row in run["workloads"] if "sequential" in row["modes"]]
        ax.set_title(f"{run['workers']} workers / {run['threads']} ONNX threads")
        for index, mode in enumerate(("sequential", "concurrent")):
            ax.plot(
                [row["tamarillo_tokens"] for row in rows],
                [row["modes"][mode]["p50_ms"] for row in rows],
                "o-",
                color=COLORS[index],
                label=mode.capitalize(),
            )
        ax.set(xlabel="Tamarillo tokens", xscale="log", yscale="log")
        ax.grid(alpha=0.2)
    axes[0].set_ylabel("Milliseconds (log)")
    axes[-1].legend()
    save(fig, output, "concurrent-inference")


def gateway(data, output):
    rows = [row for row in data["scenarios"] if row["profile"] == "sustained"]
    for key, title, y, stat in (
        (
            "gateway-throughput",
            "Sustained throughput",
            "Successful requests per second",
            lambda row: row["success_rps"],
        ),
        (
            "gateway-tail-latency",
            "Sustained tail latency",
            "P95 end-to-end milliseconds",
            lambda row: row["latency_ms"]["p95_ms"],
        ),
    ):
        fig, ax = chart(title, y, x="Concurrent clients")
        for index, target in enumerate(("direct_mock", "gateway")):
            matching = [row for row in rows if row["target"] == target]
            ax.plot(
                [row["clients"] for row in matching],
                [stat(row) for row in matching],
                "o-",
                color=COLORS[index],
                label=target.replace("_", " ").capitalize(),
            )
        ax.set_xticks(sorted({row["clients"] for row in rows}))
        ax.legend()
        save(fig, output, key)

    fig, (cpu, memory) = plt.subplots(1, 2, figsize=(10, 4.6), layout="constrained")
    fig.suptitle(
        "Load process utilization (gateway, mock and driver share the process)"
    )
    for index, target in enumerate(("direct_mock", "gateway")):
        matching = [row for row in rows if row["target"] == target]
        levels = [row["clients"] for row in matching]
        label = target.replace("_", " ").capitalize()
        cpu.plot(
            levels,
            [row["cpu_percent_one_core"] for row in matching],
            "o-",
            label=label,
            color=COLORS[index],
        )
        memory.plot(
            levels,
            [row["peak_sampled_rss_bytes"] / MIB for row in matching],
            "o-",
            label=label,
            color=COLORS[index],
        )
    for ax, y in (
        (cpu, "CPU % of one logical core"),
        (memory, "Peak sampled working set (MiB)"),
    ):
        ax.set(
            xlabel="Concurrent clients",
            ylabel=y,
            xticks=sorted({row["clients"] for row in rows}),
        )
        ax.legend()
    save(fig, output, "gateway-resources")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    def read(path):
        return json.loads(path.read_bytes())

    privacy(read(args.results / "privacy.json"), args.output)
    classifier(read(args.results / "classifier.json"), args.output)
    concurrency(
        [read(path) for path in sorted(args.results.glob("concurrency-*.json"))],
        args.output,
    )
    gateway(read(args.results / "gateway.json"), args.output)


if __name__ == "__main__":
    main()
