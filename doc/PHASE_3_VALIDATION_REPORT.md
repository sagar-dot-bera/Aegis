# Aegis Phase 3 validation report

## Executive summary

Phase 3 makes the ingress SDK independent of the provider used for inference. The gateway supports the buffered and streaming text subsets of OpenAI Chat Completions, Anthropic Messages, Gemini GenerateContent and the existing canonical API. All use AIR v1 and the same authorization, privacy, routing and reconstruction workflow.

Starting commit: `6658de5f9e23f8a9f4cab1b391017e2d148f3b4c` (Phase 2). The Phase 3 result is in the working tree; there is no final Phase 3 commit. No paid or free-tier inference calls were made. Actual inference expenditure: **$0**.

Phase 2's recorded Gemini results were not rerun or overwritten. Its pilot stopped at an upstream 429; the live privacy, matched latency and repeat-consistency experiments had not started, and the observed routing cost result was limited to a small completed subset. Phase 2 also reported a split-email detection gap. Phase 3 checks text split into parts of one message, but does not claim to solve detection across separate turns or to improve classifier accuracy.

## Architecture and supported paths

Each ingress has an explicit route and protocol-specific authentication, request validation, and output/error serializer. A packaged TOML mapping engine extracts suitable typed fields and maps roles; fixed registered transformations handle enums, while protocol code handles content, extensions, output usage and streaming. There is no point-to-point translator or runtime provider-SDK dependency.

The router intersects destination authorization with alias, feature and generation constraints before dispatch. It maintains the existing cost, Tamarillo/Switchyard and circuit-breaker policies. The guarded executor authenticates signed AIR and rechecks destination and policy on every attempt. Native Anthropic and Gemini adapters complement, rather than replace, the OpenAI-compatible and Gemini compatibility adapters.

See the [AIR specification](AIR_SPECIFICATION.md), [translation rules](PROTOCOL_TRANSLATION.md), [provider capabilities](PROVIDER_CAPABILITIES.md), [security model](PROTOCOL_SECURITY_MODEL.md), [SDK examples](SDK_COMPATIBILITY.md), and [migration guide](PHASE_3_MIGRATION_GUIDE.md).

## Compatibility and security evidence

The [machine-readable matrix](../benchmarks/results/phase3/compatibility.json) is generated from test results. It covers 16 ingress–egress pairs (32 buffered/streaming combinations); the three real SDKs additionally exercise 12 pairs (24 buffered/streaming combinations) with a local, in-process gateway and recording mock upstream. The canonical endpoint has no external SDK. The SDK group pins OpenAI 2.8.1, Anthropic 0.75.0 and Google GenAI 1.52.0. Tests check multi-turn content, system instructions, alias/automatic routing, generation controls and safe errors for authentication, unsupported operations, privacy denial, provider failure, admission saturation and deadlines.

Same-protocol property tests serialize and re-normalize generated messages and options through OpenAI, Anthropic and Gemini. Matrix tests check order, protected system text, forwarded configuration, usage accounting and stream termination across protocols. Extension tests cover model opt-in and provider affinity for Gemini thinking budget, Anthropic automatic cache control and OpenAI reasoning effort. Tests reject unsupported blocks, unknown extensions, incompatible model limits and detected sensitive stops that cannot be sanitized without changing their semantics.

Streaming tests exercise transport fragmentation down to individual bytes, bounded framing, invalid ordering, lost completion, cumulative/deduplicated usage, block-local placeholder reconstruction and cancellation/connection cleanup. Once output is committed, an interrupted stream cannot switch providers or emit a success marker. The inherited privacy and execution regressions still cover request-scoped placeholder isolation, audit failures and authorization during fallback. Tests observed no unauthorized outbound requests, extension bypasses or cross-request restores. These are fixture results, not a claim of perfect detection.

## Performance

The [Phase 2 baseline](../benchmarks/results/phase3/phase2-baseline.json) and [Phase 3 measurements](../benchmarks/results/phase3/measurements.json) use the same host (Windows 11, Python 3.13.5, 16 logical CPUs), deterministic mock provider, synthetic prompt, privacy fixture, generation configuration, and per-case warm-up. The Phase 2 source was extracted from the starting commit into a scratch directory. Results include 150 samples per mode and path, P50/P95/P99, time to first visible text, per-event processing, bounded overload, throughput, sampled process RSS and CPU time. The [latency chart](../benchmarks/results/phase3/latency.png) shows selected comparisons.

The Phase 3 translation stage total is calculated per request from non-overlapping parser, inbound normalization, capability filtering, outbound serialization, response normalization and inbound serialization spans. AIR/extension validation are reported separately but not added twice. The same-path end-to-end difference is the matched architectural comparison, not a causal attribution of every component to translation. Process RSS includes application/runtime allocations; CPU figures from short Windows batches are coarse. The benchmark measures local protocol overhead, not real-provider latency or production ONNX throughput.

| Path | Buffered P50 / P95 / P99 (ms) | First streamed text P50 (ms) | Buffered translation P50 (ms) |
| --- | ---: | ---: | ---: |
| Phase 2: OpenAI → OpenAI-compatible | 1.441 / 1.798 / 4.114 | 1.796 | Not instrumented |
| Phase 3: OpenAI → OpenAI-compatible | 1.501 / 1.753 / 3.196 | 1.633 | 0.094 |
| Phase 3: Anthropic → OpenAI-compatible | 1.574 / 1.906 / 2.155 | 1.711 | 0.091 |
| Phase 3: Gemini → OpenAI-compatible | 1.537 / 2.099 / 2.556 | 1.692 | 0.108 |
| Phase 3: Anthropic → Anthropic | 1.570 / 2.315 / 4.073 | 1.807 | 0.125 |
| Phase 3: Gemini → native Gemini | 1.588 / 1.924 / 2.022 | 1.594 | 0.126 |
| Phase 3: Aegis → OpenAI-compatible | 1.536 / 1.955 / 2.249 | 1.697 | 0.095 |

The matched OpenAI path added **0.061 ms** at buffered P50 in this run. Across the 16 Phase 3 buffered paths, median measured translation work was 0.090–0.138 ms, below the proposed 5 ms target. Median provider-side event normalization was 6.7–17.5 µs per event; ingress event serialization was 3.2–13.8 µs per event. Phase 3 serial throughput ranged from 360 to 697 requests/s across paths and modes, with sampled peak RSS of 128.1–129.9 MiB. In a 32-request burst on each version with four execution slots and no queue, exactly four succeeded, 28 received 503, and only four reached the mock provider.

Verification: **268 tests passed**, with no skips or failures. Ruff lint and format checks, strict mypy, and the offline lockfile check passed. The wheel built successfully and contains the protocol TOML resource.

## Acceptance criteria

| Requirement | Status and evidence |
| --- | --- |
| Existing Phase 2 functionality | Achieved for local regressions; historical live work preserved and not rerun. |
| Universal AIR | Achieved; version 1, typed fields, deterministic integrity binding. |
| OpenAI inbound text API | Achieved; pinned SDK and HTTP tests. |
| Anthropic inbound text API | Achieved; pinned SDK and HTTP tests. |
| Gemini inbound text API | Achieved; pinned SDK and HTTP tests. |
| Existing canonical API | Achieved; retained text routes and response shapes; see migration notes for errors. |
| Declarative translation engine | Achieved for nested scalar fields and role mapping. |
| Custom transformation handlers | Achieved; fixed registry, validation and property tests. |
| Generic OpenAI-compatible outbound adapter | Achieved; retained and extended with explicit generation capabilities. |
| Native provider adapters | Achieved for the documented text subsets; mock validated. |
| Cross-protocol buffered inference | Achieved; 16 mock-backed paths. |
| Cross-protocol text streaming | Achieved; 16 mock-backed paths. |
| Required feature silently discarded | Achieved; none observed in supported translation tests. |
| Unauthorized outbound requests | Achieved; none in tested cases. |
| Extension-based privacy bypass | Achieved; none in tested cases. |
| Cross-request placeholder restoration | Achieved; none in tested cases. |
| Round-trip semantic fidelity | Achieved for the documented native text and generation subset. |
| Unsupported features | Achieved; rejected explicitly without upstream calls. |
| Actual SDK compatibility | Achieved for the supported operations with pinned SDKs; no live provider claims. |
| Additional translation overhead | Achieved; matched measurements, stage timings and chart published. |
| Existing regression tests | Achieved; regression and benchmark property suites passed. |
| Actual API expenditure | Achieved; $0. |
| Optional live provider validation | Not evaluated. |

## Failed attempts and remaining limits

The initial SDK integration fixture passed a Starlette test client where the SDKs required an `httpx.Client`. A local HTTP transport bridge resolved the mismatch while retaining real SDK request building and parsing. A separate fixture initially checked the string representation of bearer headers, which masks credentials; the tests now assert actual recorded values. Neither was a live provider failure.

Responses API, tools, multimodal content, structured JSON/schema output, caller-supplied safety settings, block-scoped caching, and returned reasoning are deliberately not supported. Request limits, extension availability and billing behavior remain model-specific. SDK transport framing was exercised in-process, not through a TLS reverse proxy. No live native return shape or quota behavior was evaluated.

## Reproduction

```bash
uv sync --locked --dev --group sdk
uv run ruff check .
uv run ruff format --check .
uv run mypy src
uv run --group sdk --with-requirements benchmarks/requirements.txt pytest tests benchmarks/tests --junitxml=benchmarks/.pytest-tmp/phase3-tests.xml

mkdir -p benchmarks/.pytest-tmp/phase3-baseline
git archive 6658de5f9e23f8a9f4cab1b391017e2d148f3b4c | tar -x -C benchmarks/.pytest-tmp/phase3-baseline
uv run --with-requirements benchmarks/requirements.txt python -m benchmarks.runners.phase3_protocols --baseline-src benchmarks/.pytest-tmp/phase3-baseline/src --output benchmarks/results/phase3/phase2-baseline.json
uv run --with-requirements benchmarks/requirements.txt python -m benchmarks.runners.phase3_protocols --output benchmarks/results/phase3/measurements.json
uv run --group sdk --with-requirements benchmarks/requirements.txt python -m benchmarks.runners.phase3_evidence --junit benchmarks/.pytest-tmp/phase3-tests.xml
```

## Recommended Phase 4

Prioritize provider contract fixtures from verified zero-cost deployments, proxy-level cancellation and sustained load with pinned ONNX models. Before expanding tool or structured-output support, define inspection rules for schema and argument fields, then prove full-path support independently per adapter. Evaluate cross-turn detection on a held-out dataset before changing privacy or routing defaults.
