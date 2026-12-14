# Phase 4 validation report

**Disposition:** offline validation supports a conservative release. No
experimental routing or privacy setting was made a default. No new models,
dependencies, training, infrastructure, protocol versions, or external inference
calls were introduced.

## Changes and starting point

The starting revision was `0300edcb1b37e15865f3d945463a8fcca856832d`, identical
to the reviewed revision. The CI formatter failure reproduced in the Phase 4
requirements Markdown. The fix formats the affected code example; CI now also
runs the benchmark property tests with their pinned dependencies. The initial
functional baseline was 301 passing tests.

The final local run passed **304 tests**, with **zero failures and zero
skipped**, in **79.45 s**. Ruff lint and formatting and strict MyPy also passed.

Two experimental implementation issues were corrected: latest-user selection
no longer pulls in trailing assistant output, and the contextual detector now
handles explicit continuation of the Phase 2 split email after a neutral
acknowledgement. The full AIR request still goes to privacy preparation and only
the authorized, sanitized request can go to inference.

## Findings

| Area | Evidence and decision |
|---|---|
| Continuous routing | [Routing report](COMPLEXITY_ROUTING.md): historical baseline reproduced. Locked 0.52/0.88 passed calibration but missed the routing error limit on both evaluation cohorts. Keep Switchyard as the backward-compatible default. |
| Input selection and bypass | Six actual classifier-input variants and replay of 15 bypass settings. Trusted head–tail recovered coverage but increased under-routing; 4,000 approximate tokens was not an invariant boundary. Leave these changes experimental. |
| Privacy | [Context report](CONTEXTUAL_PRIVACY.md): 160-character contextual recall rose to 99.28% (831/837 chars) from 18.16% (152/837) in the frozen suite. Absolute false positives increased from 20 to 83 characters. Leave it opt-in. |
| Token estimates and caches | [Performance report](PERFORMANCE_OPTIMIZATION.md): usage matched on historical outbound payloads only. The detection cache cut repeated-history ONNX calls; a changing final turn did not hit the whole-request complexity cache. |
| Load and resource limits | Real local inference, matched in-process mock-provider bursts across five concurrency levels, plus a bounded soak. Throughput, completed goodput, rejections, incomplete streams, RSS and stage timings are reported separately. |
| Protocols and security | [Compatibility matrix](../benchmarks/results/phase4/compatibility.json) covers SDK and mock paths. Full regression includes strict sensitivity headers, restricted zero-upstream checks, signed requests, vault isolation, context admission, fallback and streaming. This is not live provider certification. |
| Downstream cost/quality | [Historical paired replay](../benchmarks/results/phase4/paired-outcomes.json) only. Thresholds were learned on independent complexity calibration, not on paired outcomes. The small and partially graded sample cannot establish noninferiority. |
| New upstream attempts | [Live status](../benchmarks/results/phase4/live.json): not evaluated; zero new calls and $0 actual external spend. Existing Phase 2 records were preserved. |

See [release statuses and recommendations](FINAL_EVALUATION.md) and the
[evidence index](../benchmarks/results/phase4/README.md) for reproduction and
dataset provenance.
