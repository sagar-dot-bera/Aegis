"""Generate static charts only from recorded Phase 4 measurements."""

import argparse
import gzip
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt


def read(folder, name):
    return json.loads((folder / f"{name}.json").read_bytes())


def save(fig, path):
    fig.savefig(path, dpi=150)
    plt.close(fig)


def complexity(folder, charts):
    report = read(folder, "complexity")
    arms = report["evaluations"]["fresh"]["arms"]
    choices = (
        "R0_switchyard",
        "R2_continuous",
        "R3_margin",
        "R3_hard_ceiling",
        "R6_trusted",
    )
    names = ("Switchyard", "Continuous", "Margin", "Hard ceiling", "Trusted head–tail")
    labels = ("weak", "moderate", "strong")
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")
    for ax, key, title in zip(axes, choices[:2], names[:2], strict=True):
        matrix = arms[key]["confusion"]
        columns = (*labels, "oversized")
        values = [[matrix[label][column] for column in columns] for label in labels]
        ax.imshow(values, cmap="Blues", vmin=0, vmax=max(sum(row) for row in values))
        for i, row in enumerate(values):
            for j, count in enumerate(row):
                ax.text(j, i, count, ha="center", va="center")
        ax.set(
            xticks=range(4),
            xticklabels=["Easy", "Moderate", "Hard", "No score"],
            yticks=range(3),
            yticklabels=["Easy", "Moderate", "Hard"],
            xlabel="Predicted class",
            ylabel="Rubric class",
            title=title,
        )
    fig.suptitle(
        f"Fresh cohort classification · {arms[choices[0]]['count']} synthetic prompts"
    )
    save(fig, charts / "complexity-confusion.png")

    grid = read(folder, "calibration")["grid"]
    raw = json.loads(gzip.decompress((folder / "complexity-rows.json.gz").read_bytes()))
    rows = raw["fresh"]["predictions"]["legacy"]
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), layout="constrained")
    for label in labels:
        axes[0, 0].hist(
            [
                row["difficulty"]
                for row in rows
                if row["label"] == label and row["difficulty"] is not None
            ],
            bins=[i / 20 for i in range(21)],
            histtype="step",
            linewidth=2,
            label=label,
        )
    axes[0, 0].legend()
    axes[0, 0].set(
        xlabel="Ordinal difficulty", ylabel="Prompts", title="Score distributions"
    )
    for metric, title in (
        ("incorrect_efficient", "Moderate/hard routed efficient"),
        ("easy_efficient", "Easy routed efficient"),
    ):
        subset = [row for row in grid if row["guard"] == "none" and row["high"] == 0.88]
        axes[0, 1].plot(
            [row["low"] for row in subset], [row[metric] for row in subset], label=title
        )
    axes[0, 1].axhline(0.1, linestyle=":", color="black")
    axes[0, 1].legend(fontsize=8)
    axes[0, 1].set(xlabel="Low threshold (calibration; high = 0.88)", ylabel="Fraction")
    for key, label in zip(choices, names, strict=True):
        arm = arms[key]
        axes[1, 0].scatter(
            arm["incorrect_efficient"], arm["easy_efficient"], label=label
        )
    axes[1, 0].legend(fontsize=8)
    axes[1, 0].set(
        xlabel="Moderate/hard routed efficient", ylabel="Easy routed efficient"
    )
    valid = [row for row in rows if row["onnx_calls"]]
    axes[1, 1].scatter(
        [row["tokens"] for row in valid], [row["ms"] for row in valid], s=8, alpha=0.5
    )
    axes[1, 1].set(
        xlabel="Actual Tamarillo input tokens",
        ylabel="Classification wall time (ms)",
        yscale="log",
    )
    save(fig, charts / "complexity-tradeoffs.png")

    fig, axes = plt.subplots(1, 3, figsize=(13, 5), layout="constrained")
    for ax, breakdown, title in zip(
        axes,
        ("by_class", "by_language", "by_family"),
        ("Per-class recall", "Language macro F1", "Task-family macro F1"),
        strict=True,
    ):
        metric = "recall" if breakdown == "by_class" else "macro_f1"
        names = list(arms["R0_switchyard"][breakdown])
        for arm, offset, label in (
            ("R0_switchyard", -0.18, "Switchyard"),
            ("R2_continuous", 0.18, "Continuous"),
        ):
            ax.barh(
                [i + offset for i in range(len(names))],
                [arms[arm][breakdown][name][metric] for name in names],
                height=0.34,
                label=label,
            )
        ax.set(yticks=range(len(names)), yticklabels=names, xlim=(0, 1), title=title)
    axes[0].legend(fontsize=8)
    save(fig, charts / "complexity-slices.png")


def local_performance(folder, charts):
    privacy = read(folder, "privacy")["boundaries"]
    cache = read(folder, "cache")["turns"]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    names = ["Isolated", "64 chars", "160 chars", "320 chars"]
    for metric in ("recall", "precision"):
        axes[0, 0].plot(
            names,
            [arm["characters"][metric] for arm in privacy.values()],
            marker="o",
            label=metric,
        )
    axes[0, 0].legend()
    axes[0, 0].set(ylabel="Fraction", title="Privacy character scores")
    axes[0, 1].bar(names, [arm["characters"]["fp"] for arm in privacy.values()])
    axes[0, 1].set(ylabel="False-positive characters", title="Over-redaction")
    for mode, phase, label in (
        ("disabled", "warm_exact", "No cache"),
        ("both", "cold", "Cold"),
        ("both", "warm_exact", "Exact repeat"),
        ("both", "warm_changed", "Changed last turn"),
    ):
        axes[1, 0].plot(
            list(cache),
            [arms[mode][phase]["latency"]["p50_ms"] for arms in cache.values()],
            marker="o",
            label=label,
        )
        axes[1, 1].plot(
            list(cache),
            [
                arms[mode][phase]["onnx_calls"]["horizon"]
                / arms[mode][phase]["requests"]
                for arms in cache.values()
            ],
            marker="o",
            label=label,
        )
    axes[1, 0].legend(fontsize=8)
    axes[1, 0].set(
        xlabel="Conversation turns",
        ylabel="P50 (ms, log scale)",
        yscale="log",
        title="Local analysis",
    )
    axes[1, 1].set(
        xlabel="Conversation turns",
        ylabel="Horizon calls / request",
        title="Repeated history",
    )
    save(fig, charts / "privacy-and-cache.png")


def load(folder, charts):
    phase3 = read(folder, "load-phase3")["arms"]["P0_phase3"]
    phase4 = read(folder, "load-phase4")["arms"]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    levels = (1, 4, 8, 16, 32)
    for label, arm in (
        ("Phase 3", phase3),
        ("Phase 4 defaults", phase4["P0_phase4_defaults"]),
        ("Phase 4 experimental combination", phase4["P9_combined_experimental"]),
    ):
        rows = [arm[str(i)] for i in levels]
        axes[0, 0].plot(
            levels, [row["goodput_rps"] for row in rows], marker="o", label=label
        )
        axes[0, 1].plot(
            levels,
            [
                row["latency"]["successful_end_to_end_ms"]["percentiles"]["p95_ms"]
                for row in rows
            ],
            marker="o",
            label=label,
        )
        axes[1, 0].plot(
            levels,
            [row["rss_bytes_start_peak_end"][1] / 2**20 for row in rows],
            marker="o",
            label=label,
        )
        axes[1, 1].plot(
            levels, [row["rejection_rate"] for row in rows], marker="o", label=label
        )
    axes[0, 0].legend(fontsize=8)
    for ax, label in zip(
        axes.flat,
        (
            "Completed requests/s",
            "Successful P95 (ms)",
            "Process peak RSS (MiB)",
            "Non-200 fraction",
        ),
        strict=True,
    ):
        ax.set(xlabel="Concurrent clients", ylabel=label, xticks=levels)
    save(fig, charts / "gateway-load.png")


def historical(folder, charts):
    outcomes = read(folder, "paired-outcomes")["common_cost_subset"]
    tokens = read(folder, "tokens")["rows"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for key, text in (
        ("always_efficient", "Efficient"),
        ("always_capable", "Capable"),
        ("threshold", "Threshold"),
        ("oracle", "Oracle"),
    ):
        row = outcomes[key]
        if row["cost"] is not None:
            axes[0].scatter(row["cost"] * 1000, row["success"]["rate"], label=text)
    axes[0].legend(fontsize=8)
    axes[0].set(
        xlabel="Historical estimated cost (milli-USD)",
        ylabel="Rubric success rate",
        title=f"Historical paired replay (n={outcomes['oracle']['n']})",
    )
    for key, label in (
        ("bytes_per_four_framed", "Bytes / 4"),
        ("tamarillo_framed_proxy", "Tamarillo proxy"),
    ):
        axes[1].scatter(
            [row["actual_input"] for row in tokens],
            [row[key] for row in tokens],
            alpha=0.6,
            label=label,
        )
    maximum = max(row["actual_input"] for row in tokens)
    axes[1].plot([0, maximum], [0, maximum], color="black", linestyle=":")
    axes[1].legend(fontsize=8)
    axes[1].set(
        xlabel="Gemini-reported input tokens",
        ylabel="Estimated tokens",
        title=f"Historical usage (n={len(tokens)})",
    )
    save(fig, charts / "historical-cost-and-usage.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    charts = args.folder / "charts"
    charts.mkdir(parents=True, exist_ok=True)
    complexity(args.folder, charts)
    local_performance(args.folder, charts)
    load(args.folder, charts)
    historical(args.folder, charts)


if __name__ == "__main__":
    main()
