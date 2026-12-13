"""Generate the Phase 3 test matrix and latency charts from recorded evidence."""

import argparse
import json
from importlib.metadata import version
from pathlib import Path
from xml.etree import ElementTree

from benchmarks.runners.phase3_protocols import KINDS, PROTOCOLS

SDK = {"openai": "openai", "anthropic": "anthropic", "gemini": "google-genai"}
EXTENSIONS = {
    ("openai", "openai_compatible"): "openai_reasoning",
    ("anthropic", "anthropic"): "anthropic_cache",
    ("gemini", "gemini_native"): "gemini_thinking",
}


def compatibility(junit):
    tests = list(ElementTree.parse(junit).iter("testcase"))
    passed = {test.attrib["name"] for test in tests if len(test) == 0}
    cells = []
    for protocol in PROTOCOLS:
        for kind in KINDS:
            mock = {
                mode: f"test_cross_protocol_text[{stream}-{kind}-{protocol}]" in passed
                for stream, mode in ((False, "buffered"), (True, "streaming"))
            }
            sdk = {
                mode: (
                    f"test_pinned_sdk_matrix[{stream}-{kind}-{protocol}]" in passed
                    if protocol in SDK
                    else None
                )
                for stream, mode in ((False, "buffered"), (True, "streaming"))
            }
            error_checks = [
                test.attrib["name"]
                for test in tests
                if test.attrib["name"].startswith("test_pinned_sdk_errors[")
                and test.attrib["name"].endswith(f"-{protocol}]")
            ]
            native_extension = EXTENSIONS.get((protocol, kind))
            features = {
                **{
                    mode: "mock_validated" if tested else "not_evaluated"
                    for mode, tested in mock.items()
                },
                "system_instructions": "mock_validated"
                if all(mock.values())
                else "not_evaluated",
                "generation": {
                    "fields": [
                        "max_output_tokens",
                        "temperature",
                        "top_p",
                        "stop_sequences",
                    ],
                    "status": "mock_validated"
                    if all(mock.values())
                    else "not_evaluated",
                },
                "usage": "mock_validated" if all(mock.values()) else "not_evaluated",
                "error_translation": (
                    "sdk_validated_shared_ingress"
                    if error_checks and all(check in passed for check in error_checks)
                    else "mock_validated_shared_rate_limit"
                    if f"test_shared_rate_limit_and_protocol_safe_errors[{protocol}]"
                    in passed
                    else "not_evaluated"
                ),
                "extensions": [native_extension]
                if native_extension
                else (list(EXTENSIONS.values()) if protocol == "canonical" else []),
                "extension_scope": (
                    "model opt-in; only the matching outbound kind"
                    if protocol == "canonical"
                    else "model opt-in; same-protocol extension only"
                ),
                "media_tools_schemas": "unsupported",
            }
            if protocol == "canonical":
                features["extensions"] = [
                    extension
                    for (_, outbound), extension in EXTENSIONS.items()
                    if outbound == kind
                ]
            cells.append(
                {
                    "inbound": protocol,
                    "outbound": kind,
                    "implementation": "implemented_text_subset",
                    "mock": mock,
                    "sdk": sdk,
                    "live_provider": "not_evaluated",
                    "features": features,
                    "limitations": [
                        "One text candidate; provider-specific extras are rejected.",
                        "Native outbound permits at most one leading system message.",
                        "Usage depends on what the model reports.",
                    ],
                }
            )
    return {
        "schema_version": 1,
        "sdk_versions": {
            protocol: version(package) for protocol, package in SDK.items()
        },
        "tests": {
            "total": len(tests),
            "passed": sum(len(test) == 0 for test in tests),
            "failed": sum(test.find("failure") is not None for test in tests),
            "errors": sum(test.find("error") is not None for test in tests),
            "skipped": sum(test.find("skipped") is not None for test in tests),
        },
        "paths": cells,
    }


def chart(folder):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    baseline = json.loads((folder / "phase2-baseline.json").read_text(encoding="utf-8"))
    phase3 = json.loads((folder / "measurements.json").read_text(encoding="utf-8"))
    cases = (
        ("openai", "openai_compatible", "OpenAI → OpenAI-compatible"),
        ("anthropic", "openai_compatible", "Anthropic → OpenAI-compatible"),
        ("gemini", "openai_compatible", "Gemini → OpenAI-compatible"),
        ("anthropic", "anthropic", "Anthropic → Anthropic"),
        ("gemini", "gemini_native", "Gemini → native Gemini"),
        ("canonical", "openai_compatible", "Aegis → OpenAI-compatible"),
    )
    indexed = {
        (row["inbound"], row["outbound"], row["stream"]): row
        for row in phase3["results"]
    }
    labels = ["Phase 2 · OpenAI → OpenAI-compatible", *(label for _, _, label in cases)]
    fig, axes = plt.subplots(
        1, 2, figsize=(13, 5.4), sharex=True, sharey=True, layout="constrained"
    )
    for ax, stream, key, title in (
        (axes[0], False, "end_to_end_ms", "Buffered end-to-end"),
        (axes[1], True, "first_content_ms", "Streaming time to first text"),
    ):
        rows = [baseline["results"][int(stream)]]
        rows.extend(indexed[(protocol, kind, stream)] for protocol, kind, _ in cases)
        medians = [row["latency_ms"][key]["p50"] for row in rows]
        tail = [row["latency_ms"][key]["p95"] for row in rows]
        ax.barh(
            labels, medians, color=["#64748b", *(["#147d85"] * len(cases))], label="P50"
        )
        ax.scatter(
            tail, labels, color="#a24720", marker="D", s=24, label="P95", zorder=3
        )
        ax.grid(axis="x", alpha=0.25)
        ax.set_axisbelow(True)
        ax.set_title(title)
        ax.set_xlabel("Milliseconds")
    axes[0].invert_yaxis()
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="outside lower center", ncols=2, frameon=False)
    fig.suptitle("Aegis Phase 3: matched in-process text fixtures", weight="bold")
    fig.savefig(folder / "latency.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--junit", required=True, type=Path)
    parser.add_argument(
        "--results", type=Path, default=Path("benchmarks/results/phase3")
    )
    args = parser.parse_args()
    report = compatibility(args.junit)
    (args.results / "compatibility.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    chart(args.results)


if __name__ == "__main__":
    main()
