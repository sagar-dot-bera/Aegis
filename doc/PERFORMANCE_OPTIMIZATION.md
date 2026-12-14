# Phase 4 performance evidence

## Token estimation

The historical replay uses **provider-reported** Phase 2 Gemini counts and the
recorded outbound payload, not the original unredacted text. See
[tokens.json](../benchmarks/results/phase4/tokens.json) for matched counts, error
and underestimation by category. The local Tamarillo encoder is a comparison
proxy, not a Gemini tokenizer; no provider-specific tokenizer or reference
multilingual Gemini tokenization was established. Aegis keeps conservative
context accounting independent of estimated cost; the expected-output heuristic
never changes the hard generation maximum. Neither estimates nor placeholder mock
usage constitute provider billing evidence.

Across 22 completed observations, input-token MAE was 118.59 for UTF-8 bytes
with message allowance, 37.55 for provider-aware bytes/4 with framing, and 33.50
for the framed Tamarillo proxy. Conservative context accounting never
underestimated and overestimated by 143.68 tokens on average. Expected output
length reduced MAE from 1,008.05 (hard ceiling as estimate) to 340.77, still
overestimating every sample. Cheaper tariffs ranked the cheaper realized tier
in all six common-cost pairs; both tariffs favor the same tier on input and
output, so this is not a test of price crossover.

## Caches

Five exact repeats and five changed-final-turn repeats followed each cold
request. Each turn contains a user and assistant message except for the final
user turn. Tests used one CPU thread per pinned model. These are local-analysis
latencies, excluding provider and HTTP time.

| Turns | No cache, exact-repeat P50 | Both caches, exact-repeat P50 | No cache, changed-turn P50 | Both caches, changed-turn P50 |
|---:|---:|---:|---:|---:|
| 5 | 294.9 ms | 0.3 ms | 299.3 ms | 50.2 ms |
| 10 | 646.5 ms | 0.6 ms | 745.3 ms | 92.7 ms |
| 20 | 1,309.7 ms | 0.9 ms | 1,501.9 ms | 180.6 ms |
| 50 | 3,126.9 ms | 1.2 ms | 3,026.6 ms | 443.2 ms |

For 50 turns, five changed-turn requests went from 495 to five Horizon calls;
Tamarillo still ran five times. The whole-request complexity cache helps exact
repeats but not new turns. This makes the detection cache the more plausible
opt-in for repeated histories; enable it only after measuring application
traffic. In cold requests there was no call reduction. Per-request policy and
token replacement still rerun; keys are process-local, keyed, revision- and
namespace-specific. See [per-arm timings, events, and CPU measurements](../benchmarks/results/phase4/cache.json).

## Ingress, upstream and load

Admission and read deadlines bound request buffering; success, validation
failure, timeouts, and cancellation release permits. Buffered HTTP responses
are bounded after decoding; an over-limit streamed response is interrupted
without a successful completion marker. These paths are exercised with the
recording mock, including compressed oversize responses.

[Phase 3](../benchmarks/results/phase4/load-phase3.json) uses source revision
`9bcfae7` and the same pinned CPU artifacts as [Phase 4](../benchmarks/results/phase4/load-phase4.json).
The in-process workload mixes protocols, buffering/streaming, and short,
moderate-length, repeated and privacy-heavy requests. Results separate HTTP
rejections, incomplete SSE responses after HTTP 200, and completed goodput.
Gateway latency excludes the measured mock handler call, not real network time.
Reported RSS is sampled after bursts; process CPU is expressed as percent of one
core. Queue wait is a pressure proxy, not a measurement of queue depth.
The short soak is a smoke test, not proof of long-run leak absence. Small-sample
tail percentiles are descriptive. The load ablation's ordinary documents rarely
exceed the classifier budget; long-context quality and token counts are covered
separately in the [routing experiment](COMPLEXITY_ROUTING.md).

At concurrency 8, Phase 3, Phase 4 default, detection-cache-only and the
experimental combination completed about 6.26, 5.12, 18.89 and 252.76 requests/s
respectively. The last figure is a best-case replay of a small repeated fixture
that warms both caches, not expected service throughput. At concurrency 32,
both baselines completed 64/128: Phase 3 returned 48 non-200 responses plus
16 incomplete streams after 200, while Phase 4 rejected 64 at HTTP level and
emitted no incomplete successful-status streams. Run order, shared process RSS
across arms, and workstation contention constrain comparisons. The two ~15 s
soaks cannot rule out resource leaks.
