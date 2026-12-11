"""Render measured Phase 2 charts; no plots are emitted for empty series."""

import statistics


def plot(output, data):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    directory = output / "charts"
    directory.mkdir(exist_ok=True)

    def finish(name, title, ylabel, detail):
        plt.title(title)
        plt.ylabel(ylabel)
        plt.grid(axis="y", alpha=0.25)
        plt.figtext(0.12, 0.015, detail, wrap=True, fontsize=8)
        plt.tight_layout(rect=(0, 0.06, 1, 1))
        plt.savefig(directory / f"{name}.png", dpi=160)
        plt.close()

    def bar(name, title, ylabel, values, detail):
        values = [(label, value) for label, value in values if value is not None]
        if not values:
            return
        labels, heights = zip(*values, strict=True)
        plt.figure(figsize=(8, 4.4))
        plt.bar(labels, heights, color="#246874")
        plt.xticks(rotation=25, ha="right")
        finish(name, title, ylabel, detail)

    strategies = data["strategies"]
    n = strategies["aegis"]["n"]
    if n:
        cost_strategies = data["matched_cost_strategies"]
        cost_n = cost_strategies["aegis"]["n"]
        cost_note = f"Complete-cost paired tasks: {cost_n}/{n}. Standard paid-tier estimates, not actual charges."
        bar(
            "01-routing-cost",
            "Estimated production cost by strategy",
            "Estimated USD",
            [(name, row["cost"]) for name, row in cost_strategies.items()],
            cost_note,
        )
        plt.figure(figsize=(8, 4.4))
        labels = list(strategies)
        rates = [strategies[name]["success"] for name in labels]
        plt.bar(
            labels,
            [r["rate"] for r in rates],
            color="#246874",
            yerr=[
                [max(0, r["rate"] - r["wilson95"][0]) for r in rates],
                [max(0, r["wilson95"][1] - r["rate"]) for r in rates],
            ],
            capsize=3,
        )
        plt.xticks(rotation=25, ha="right")
        finish(
            "02-routing-success",
            "Paired routing task success",
            "Fraction passed",
            f"Paired tasks: {n}. Error bars are marginal Wilson 95% intervals.",
        )
        quality_cost = [
            (name, row["cost"], row["mean_quality"])
            for name, row in cost_strategies.items()
            if row["cost"] is not None
        ]
        if len(quality_cost) > 1:
            plt.figure(figsize=(8, 4.4))
            frontier = []
            for name, cost, quality in sorted(
                quality_cost, key=lambda point: (point[1], -point[2])
            ):
                plt.scatter(cost, quality, label=name)
                if not frontier or quality > frontier[-1][1]:
                    frontier.append((cost, quality))
            plt.plot(*zip(*frontier, strict=True), color="gray", alpha=0.55)
            plt.xlabel("Estimated USD")
            plt.legend()
            finish(
                "03-pareto",
                "Routing quality–cost frontier",
                "Mean quality score",
                cost_note,
            )
        bar(
            "04-cost-per-success",
            "Estimated cost per successful task",
            "Estimated USD/success",
            [(name, row["cost_per_success"]) for name, row in cost_strategies.items()],
            cost_note,
        )
        per_category = data["per_category"]
        plt.figure(figsize=(10, 4.4))
        categories = list(per_category)
        for label, color, offset in (
            ("always_efficient", "#246874", -0.19),
            ("always_capable", "#bf7e29", 0.19),
        ):
            plt.bar(
                [i + offset for i in range(len(categories))],
                [per_category[c][label]["success"]["rate"] for c in categories],
                width=0.36,
                label=label,
                color=color,
            )
        plt.xticks(
            range(len(categories)),
            [f"{c} (n={per_category[c]['aegis']['n']})" for c in categories],
            rotation=25,
            ha="right",
        )
        plt.legend()
        finish(
            "05-category-success",
            "Model outcome by category",
            "Fraction passed",
            "Paired outcomes only; category estimates are exploratory.",
        )
        bar(
            "06-incorrect-efficient",
            "Incorrect efficient routes by category",
            "Fraction of efficient selections",
            [
                (
                    f"{category} (n={values['aegis']['incorrect_efficient']['n']})",
                    values["aegis"]["incorrect_efficient"]["rate"],
                )
                for category, values in per_category.items()
            ],
            "Numerator: efficient failed while capable passed. Categories with no efficient choices omitted.",
        )
    calibration = data["calibration"]
    if calibration:
        grid = [
            item
            for item in calibration["grid_calibration_only"]
            if item["cost"] is not None
        ]
        if grid:
            plt.figure(figsize=(8, 4.4))
            color = plt.scatter(
                [item["cost"] for item in grid],
                [item["success"]["rate"] for item in grid],
                c=[item["strong"] for item in grid],
                cmap="viridis",
            )
            plt.colorbar(color, label="Strong threshold")
            plt.xlabel("Estimated USD")
            finish(
                "07-calibration",
                "Tamarillo calibration grid",
                "Fraction passed",
                f"Calibration only, n={grid[0]['n']}; points can overlap. Held-out labels did not select thresholds.",
            )
    paired_scores = [item for item in data["classifier"] if item["distribution"]]
    if paired_scores:
        plt.figure(figsize=(8, 4.4))
        for tier, offset in (("efficient", -0.04), ("capable", 0.04)):
            plt.scatter(
                [item["distribution"]["strong"] for item in paired_scores],
                [float(item[tier]["passed"]) + offset for item in paired_scores],
                label=tier,
                alpha=0.6,
            )
        plt.yticks([0, 1], ["Fail", "Pass"])
        plt.legend()
        plt.xlabel("Tamarillo strong score")
        finish(
            "08-score-outcome",
            "Classifier score vs downstream outcome",
            "Observed outcome",
            f"n={len(paired_scores)} paired requests. Vertical offsets distinguish series, not probabilities.",
        )

    privacy = data["privacy"]
    quality = {}
    for name, variant, metric in (
        ("original", "original", "raw_quality"),
        ("redacted", "redact", "raw_quality"),
        ("tokenized", "tokenize", "raw_quality"),
        ("restored", "tokenize", "reconstructed_quality"),
    ):
        values = [
            row[metric]["quality_score"] for row in privacy if row["variant"] == variant
        ]
        if values:
            quality[f"{name} (n={len(values)})"] = statistics.mean(values)
    bar(
        "09-privacy-quality",
        "Privacy variants and downstream quality",
        "Mean quality score",
        quality.items(),
        "Tokenized scoring uses identifiable placeholders; restored scoring uses original fictional values.",
    )
    tokenized = [row for row in privacy if row["variant"] == "tokenize"]
    if tokenized:
        kept = sum(row["provider_placeholders_preserved"]["count"] for row in tokenized)
        sent = sum(row["provider_placeholders_preserved"]["n"] for row in tokenized)
        verified = sum(row["verifiable_returned_placeholders"] for row in tokenized)
        exact = sum(
            row["verifiable_returned_placeholders"]
            for row in tokenized
            if row["exact_restoration"]
        )
        bar(
            "10-placeholder",
            "Placeholder preservation and reconstruction",
            "Fraction",
            [
                (f"preserved (n={sent})", kept / sent if sent else None),
                (
                    f"exactly restored (n={verified})",
                    exact / verified if verified else None,
                ),
                (
                    f"restored task passed (n={len(tokenized)})",
                    statistics.mean(
                        row["reconstructed_quality"]["passed"] for row in tokenized
                    ),
                ),
            ],
            "Preservation counts unique IDs; exact restoration counts verifiable occurrences; task pass includes grading.",
        )
    local = data["local_privacy"]
    if local:
        live = [r for r in privacy if r["variant"] != "original"]
        exposure = [
            (
                f"local {variant} (n={len(local)})",
                statistics.mean(
                    bool(r["variants"][variant]["exposed_fragment_indexes"])
                    for r in local
                ),
            )
            for variant in ("redact", "tokenize")
        ]
        for variant in ("redact", "tokenize"):
            rows = [r for r in live if r["variant"] == variant]
            if rows:
                exposure.append(
                    (
                        f"outbound {variant} (n={len(rows)})",
                        statistics.mean(
                            bool(r["exposed_fragment_indexes"]) for r in rows
                        ),
                    )
                )
        bar(
            "11-exposure",
            "Residual labeled privacy fragments",
            "Fraction of requests",
            exposure,
            "Local bars inspect prepared synthetic payloads without transmission; outbound bars require live data.",
        )
    originals = {r["task_id"]: r for r in privacy if r["variant"] == "original"}
    overhead = []
    for variant, key in itertools_product_tokens():
        changes = [
            r[key] - originals[r["task_id"]][key]
            for r in privacy
            if r["variant"] == variant
            and r["task_id"] in originals
            and r[key] is not None
            and originals[r["task_id"]][key] is not None
        ]
        if changes:
            overhead.append(
                (f"{variant} {key} (n={len(changes)})", statistics.mean(changes))
            )
    bar(
        "12-token-overhead",
        "Privacy token overhead",
        "Mean paired change in tokens",
        overhead,
        "Privacy variant minus original for the same task and model.",
    )
    matched = data["matched_latency"]
    if matched:
        plt.figure(figsize=(8, 4.4))
        for label, color in (("direct", "#246874"), ("gateway", "#bf7e29")):
            plt.scatter(
                range(len(matched)),
                [r[f"{label}_ms"] for r in matched],
                color=color,
                label=label,
            )
        plt.xticks(
            range(len(matched)),
            [r["prompt_class"] for r in matched],
            rotation=25,
            ha="right",
        )
        plt.legend()
        finish(
            "13-latency",
            "Direct vs gateway latency",
            "Milliseconds",
            f"n={len(matched)} same-prompt/model/settings pairs; sequential traffic.",
        )
        component_samples = {}
        for row in matched:
            for key, value in (row["components"] or {}).items():
                component_samples.setdefault(key, []).append(value)
        bar(
            "14-gateway-components",
            "Gateway component timings",
            "Mean milliseconds",
            [
                (
                    f"{key.removesuffix('_ms')} (n={len(samples)})",
                    statistics.mean(samples),
                )
                for key, samples in component_samples.items()
            ],
            "Components overlap and must not be added; n is the number of measured requests per component.",
        )
    repeats = data["response_consistency"]
    if repeats:
        bar(
            "15-consistency",
            "Quality variability on repeated requests",
            "Observed quality range",
            [
                (
                    f"{r['task_id']} #{i + 1} (n={r['n']})",
                    max(r["quality"]) - min(r["quality"]),
                )
                for i, r in enumerate(repeats)
            ],
            "Ranges for identical generation settings; zero does not establish deterministic generation.",
        )


def itertools_product_tokens():
    return (
        (variant, key)
        for variant in ("redact", "tokenize")
        for key in ("input_tokens", "output_tokens")
    )
