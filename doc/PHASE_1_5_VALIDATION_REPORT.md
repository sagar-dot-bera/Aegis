# Aegis Phase 1.5: privacy and performance validation

This work covers the supplied [Phase 1.5 requirements](validation_phase_1_5.md), through their final item on separate versus shared executors. It preserves CPU-only local analysis and authorized routing. No external generative model, paid API, or training job was used.

**Summary:** Character recall improved from 93.67% to 96.51% on the Phase 1 regression corpus and from 45.76% to 89.98% on fresh scenarios. Four shared workers with one ONNX thread per model delivered the highest goodput at 8–32 mixed clients. Batched ONNX windows matched outputs on the boundary fixture but were slower, so sequential windows remain enabled. See the [reproduction guide](../benchmarks/README.md) and [checksummed measurements](../benchmarks/results/phase15-measurements.zip).

## Implementation

- **One request-local text view.** Presidio and deterministic recognizers share a Unicode NFKC view with original code-point offsets. The view handles invisible joiners, combining marks, full-width text and horizontal Unicode spaces without joining lines or deleting arbitrary separators. Unchanged text uses one representation. If the view changes, it adds normalized evidence rather than substituting it for the original Horizon evidence.
- **Credential values and structured PII.** Recognizers isolate field values in JSON, environment assignments and config/log records, support quoted punctuation, bearer/authorization headers, narrowly shaped provider credentials and bounded private-key/multiline blocks. Card detection validates Luhn and numeric context boundaries, including Unicode decimal digits and supported separators. Phone handling accounts for international formatting and excludes ordinary labeled identifiers and date-like values; an identifier label does not veto a complete Luhn-valid card. Contextual name fields and street/suite forms complement Horizon rather than trying to infer arbitrary misspelled identities.
- **Policy preservation.** Projection and overlap merge keep original categories. Broad SECRET and a precise credential category can both apply. Canonical aliases share constraints; a conflicting rule cannot overwrite a stricter one. All message/destination restrictions are resolved before payload reconstruction, and reconstruction copies the message once.
- **Conversation scope.** Each message is scanned independently with its original role and offsets. This handles structured entities spread across a history, not an unlabeled value split across turns. Concatenating messages or assuming the next turn continues a credential field would create false entities from unrelated text. The fresh evaluation includes both ordinary multi-message evidence and a cross-role continuation stress case.
- **CPU/runtime.** Each message's deterministic scans share one bounded job. Horizon keeps sequential overflow windows but validates the actual output shape and computes token confidence in a vectorized pass for non-background tokens. Sessions remain pinned, reused and CPU-only. The total configured native workers and pending slots can be partitioned between classifier and privacy; both modes still hold permits until the underlying job finishes. Streaming overload now returns the same safe error code as non-streaming overload in an SSE error event.

## Baselines, data and scoring

The Phase 1 source was pinned at commit **7ac78e7** and loaded ahead of the working source for baseline evaluation. An unchanged replay reproduced the archived Phase 1 regression recall and F1 exactly (93.67% and 92.02%). The original regression data are no longer independent because Phase 1 observations informed these changes. The Phase 1 measurements and [report](OFFLINE_VALIDATION_REPORT.md) remain intact.

The fresh **173-request** synthetic corpus has **42 calibration** and **131 scoring** requests. It was frozen before scoring either variant (SHA-256 `b1324f04d5ae3f3f484d8a6315d64c97cf95ef1cee8db1bfd0b3aafdeffc0fa9`). Scenario templates are newly authored, not derived from Phase 1 evaluation rows, but are not independently annotated by a human. Families are disjoint by split, with new names, addresses and contexts, reserved fictional phone/email examples, published test-card numbers and fabricated secrets. No real credential was used. Scenario counts are small and some templates share vocabulary, so results estimate this synthetic workload, not production recall. Gold annotations were not edited after scoring.

Phase 1 uses its historical .30 evaluation threshold. The improved pipeline selects a separate threshold for each cohort by calibration-only character F1, with lower leakage as tie-breaker. Both improved ablations use the threshold selected by the complete improved arm. “No normalization” disables both deterministic normalized views and normalized Horizon passes. “No additional recognizers” removes the supplemental contextual name/address, email-spacing, auth/provider and key-block rules, retaining the improved base email, assignment, number and dictionary rules. Detection experiments share the existing Phase 1 span/character scorer. Percentiles are summaries of observed requests, not statistical confidence bounds.

## Privacy measurements

Character percentages use union-of-covered positions; typed scores require the same original offsets and category after merge. “Residual” is the fraction of requests with at least one uncovered gold character. “Over-red.” is the fraction of non-gold characters covered. Negative FP is the fraction of unannotated requests with any detection. P95 is detection/merge latency, not gateway latency.

### Phase 1 regression set (880 requests)

| Pipeline | Char. precision | Char. recall | Char. F1 | Typed precision / recall | Residual | Over-red. | Negative FP | P95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Phase 1 | 90.43% | 93.67% | 92.02% | 29.54% / 37.22% | 15.91% | 1.23% | 11.25% | 55.21 |
| Improved | 96.62% | **96.51%** | 96.57% | 47.46% / 58.11% | 7.16% | 0.42% | 11.25% | 95.64 |
| No normalization | 96.68% | 91.93% | 94.24% | 41.97% / 51.11% | 15.68% | 0.39% | 11.25% | 62.91 |
| No added recognizers | 97.39% | 95.39% | 96.38% | 44.88% / 55.00% | 10.34% | 0.32% | 11.25% | 85.01 |

The selected .30 threshold matched Phase 1's threshold, so the regression gain is not from lowering the cutoff. Calibration F1 at .30/.50/.70/.90 was 97.49% / 97.34% / 97.23% / 96.75%. Clean recall went from 97.38% to 98.39%, and noisy recall from 91.44% to 95.39%. The 24 boundary-crossing requests improved from 95.73% to 100.00% character coverage; improved detection P95 for this small long-input slice was 2,043.88 ms.

### Fresh scoring families (131 requests)

| Pipeline | Char. precision | Char. recall | Char. F1 | Typed precision / recall | Residual | Over-red. | Negative FP | P95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Phase 1 | 78.56% | 45.76% | 57.83% | 25.40% / 26.45% | 43.51% | 4.59% | 33.33% | 59.46 |
| Improved | 98.59% | **89.98%** | 94.09% | 78.95% / 74.38% | 7.63% | 0.47% | 6.67% | 77.28 |
| No normalization | 98.71% | 87.48% | 92.75% | 78.63% / 76.03% | 12.21% | 0.42% | 6.67% | 67.64 |
| No added recognizers | 98.16% | 68.55% | 80.72% | 65.66% / 53.72% | 26.72% | 0.47% | 6.67% | 81.59 |

Fresh calibration picked .90 (95.93% F1, versus 95.76% at .30/.50/.70). This small synthetic calibration does not justify changing the application's default .50. The fixed-threshold ablations show that added recognizers contributed 21.43 percentage points of fresh character recall and normalization contributed 2.50 points. The extra model pass on changed input is visible: full-pipeline P95 was 9.64 ms higher than without normalization on fresh data, and 32.73 ms higher on the regression corpus. Individual timings include ONNX variance, so the difference is not a standalone CPU cost of string normalization.

| Category | Regression: Phase 1 → improved | Fresh: Phase 1 → improved |
|---|---:|---:|
| Name | 92.76% → 97.82% | 100.00% → 100.00% |
| Email | 99.79% → 99.97% | 76.45% → 100.00% |
| Phone | 90.60% → 98.54% | 95.26% → 100.00% |
| Address | 89.24% → 100.00% | 98.19% → 100.00% |
| Card | 86.73% → 93.74% | 70.00% → 100.00% |
| API key | 82.88% → 82.88% | 0.00% → 100.00% |
| Password | 93.91% → 94.69% | 0.00% → 100.00% |
| Configured confidential phrase | 92.04% → 92.04% | 100.00% → 100.00% |
| Token | Not annotated | 0.00% → 66.67% |
| Other secret | Not annotated | 32.93% → 100.00% |

All 10 fresh residual requests came from the deliberately split cross-role credential family. The 24 marked fresh noisy requests were fully covered, but the overall fresh result remains **89.98%**; do not extrapolate the regression set's 96.51% to independent data. Unlabeled continuations and intentionally corrupted terms need additional policy/context, not looser blanket secret rules. No held-out annotations were changed and no detector was retuned against the scoring results.

## Local CPU profiling and optimization decisions

Measurements used the same Windows host as Phase 1 (10 physical / 16 logical CPUs, Python 3.13.5, ONNX Runtime 1.32.0). Each stage below is measured with warmed, serial synthetic model calls. “Window access” times reading the tokenizer's overflow representations; the tokenizer time includes their creation. “Decode + assembly” is the residual after instrumented tokenization, window access and ONNX execution, so it includes Python overhead. These are per-stage medians of separate samples and need not sum exactly.

| Stage, P50 ms | Short Phase 1 | Short improved | Long Phase 1 | Long improved |
|---|---:|---:|---:|---:|
| Horizon tokenization | 0.091 | 0.090 | 1.396 | 1.336 |
| Horizon window access | 0.002 | 0.002 | 0.028 | 0.029 |
| Horizon ONNX | 25.12 | 24.66 | 1,580.62 | 1,547.96 |
| Horizon decode + assembly | 0.239 | 0.165 | 8.501 | 1.024 |
| Tamarillo tokenization | 0.103 | 0.099 | 1.782 | 1.762 |
| Tamarillo ONNX | 7.81 | 7.63 | 504.29 | 504.06 |
| Deterministic regex scan | 0.039 | 0.066 | 0.857 | 1.818 |
| Presidio scan including its local view | 0.139 | 0.084 | 4.258 | 1.065 |
| Standalone normalization operation | 0.041 | 0.001 | 3.012 | 0.001 |
| Merge | 0.009 | 0.012 | 0.018 | 0.013 |

Improved pure decode was 0.109 ms (short) and 0.733 ms (long). A noisy short prompt took 0.048 ms for the normalized text/offset operation; additional **model execution**, not string normalization, explains the larger detection-latency cost seen in the ablation. The lightweight rules perform more work now; ONNX, not regex, merge, or tokenizer time, remains the main local compute cost. Long-input process working-set samples peaked at 643.9 MiB in the original and 643.0 MiB in the improved serial profiles.

### Window batching

The pinned ONNX inputs and output have symbolic batch and sequence dimensions. The test placed a synthetic sensitive value across the real first-window edge and used windows of 512 and 243 tokens. Padding used the declared token ID 0 and a zero attention mask for padding positions. The experiment sliced the padded output to each original window length and kept original offsets. Four paired runs had **zero max absolute logit difference** on unpadded positions, identical labels and identical threshold masks at .30/.50/.70/.90. Both modes preserve the original model's coverage on this fixture (17/24 annotated characters at .50 before deterministic recognizers); equivalent output is not perfect output.

The initial standalone profiler looked for a literal `[PAD]` token and did not run the batch comparison. The dedicated batch run uses the pinned model configuration's numeric pad ID and supersedes that initial probe.

Batched P50 was **1,022.94 ms**, versus **707.67 ms** sequential. The first sequential and batched observations ended at approximately 573 and 598 MiB respectively. The maximum process high-water observation was approximately 615 MiB with both modes sharing the process/arena; it is not a separately attributable batch peak. Batching ran about 45% slower at median in this case, so production keeps sequential windows.

### ONNX settings

| Original-source setting | Model construction (ms) | First short Horizon (ms) | Warm short ONNX P50 (ms) | Warm long ONNX P50 (ms) |
|---|---:|---:|---:|---:|
| All optimizations, intra/inter 1/1, arena on | 2,348.1 | 25.69 | 25.12 | 1,581 |
| Graph optimizations off | 2,078.6 | 26.66 | 25.73 | 1,783 |
| Basic graph | 2,262.8 | 27.60 | 24.19 | 1,609 |
| Extended graph | 2,305.1 | 25.08 | 25.38 | 1,651 |
| Intra/inter 2/2, parallel graph execution | 2,651.1 | 20.75 | 20.24 | 1,145 |
| Arena/memory pattern off | 2,590.6 | 23.96 | 23.01 | 1,709 |

These are short exploratory runs, not evidence that any graph variant is accuracy-equivalent on the whole corpus. The 2/2 cell varies both thread dimensions and execution mode, so it cannot isolate an inter-op effect. Short pre-long working set varied by only a few MiB across original-source settings. Startup includes artifact verification and both sessions; first short inference and warm ONNX time are distinct. Keep the pinned quantized graph and provider, default graph/arena and sequential ONNX execution. Benchmark per-model intra-op tuning under load rather than optimizing for a single isolated call. No further quantization was performed.

## End-to-end load and resource management

### Repeated Phase 1 reference workload

The gateway and deterministic provider communicated over real loopback HTTP/HTTPS; the same 25 ms mock delay, admission bounds, streaming mix and per-level duration applied. P95 gateway-only overhead excludes time waiting in the upstream adapter and is computed over succeeded requests. Native queue is the sum of observed **enqueue-to-worker-start** waits per request, including privacy and classifier jobs; the jobs may overlap. It is not the same as admission wait and should not be added to total overhead or compared as disjoint time.

| Concurrent clients | Replayed Phase 1 P95 (ms) | Improved P95 (ms) | Phase 1 / improved goodput (requests/s) | Improved admission P95 (ms) | Improved native queue P95 (ms) | Phase 1 / improved overload |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 44.20 | 46.68 | 10.78 / 10.64 | 0.02 | 2.01 | 0.00% / 0.00% |
| 2 | 52.12 | 55.62 | 18.94 / 20.80 | 0.02 | 21.66 | 0.00% / 0.00% |
| 4 | 72.29 | 64.72 | 36.90 / 40.54 | 0.01 | 45.84 | 0.00% / 0.00% |
| 8 | 189.64 | 163.04 | 36.26 / 39.65 | 0.01 | 174.62 | 0.00% / 0.00% |
| 16 | 353.91 | 423.02 | 41.78 / 36.46 | 257.95 | 215.17 | 0.00% / 0.00% |
| 32 | 559.11 | 633.56 | 26.91 / 24.26 | 424.16 | 66.58 | 69.34% / 65.66% |

The shared two-worker baseline replay varied from historical Phase 1 at higher concurrency (historical P95 213.7 ms at eight and 456.1 ms at sixteen). Against the contemporaneous replay, the treatment improved P95 at four and eight clients but regressed at sixteen. Goodput and overload rates matter more than latency conditioned on success at 32 clients. The final fixture completed the eight-client burst, rejected 14/32 requests in the saturation burst, and recovered at one client. Peak admitted work never exceeded 16.

At eight clients, improved native wait P95 was 174.62 ms in aggregate versus 58.27 ms for native compute, while admission queue P95 was only 0.01 ms. Privacy preparation P95 was 154.56 ms, classification P95 89.11 ms and Switchyard selection P95 0.007 ms. Above eight clients, admission delay is also material. This isolates worker contention from Switchyard and supports testing bigger or reserved pools before recommending a deployment configuration.

### Matched mixed-conversation executor matrix

One in six sustained requests (approximately, over a finite closed-loop run) carried an extra context message. That mix is intentionally heavier than the short reference and exercises both buffered and streaming responses. All rows use the same gateway limits of 8 active + 8 pending requests and 16 pending native jobs. Split variants reserve one worker for Tamarillo inside the same total worker and pending budgets. Successful-request P95 should be read with goodput and overload; these are brief, co-hosted fixture runs, not production traffic.

| Source / native configuration | 8 clients: P95 ms / goodput | 16 clients: P95 ms / goodput | 32 clients: P95 ms / goodput | 8 / 16-client overload | 16-client native queue P95 (ms) | 16-client CPU (% of one core) |
|---|---:|---:|---:|---:|---:|---:|
| Phase 1, shared 2, ONNX 1 | 905.8 / 16.14 | 1,189.8 / 18.11 | 1,613.7 / 12.13 | 0.0% / 0.0% | 675.4 | 54.4% |
| Improved shared 2, ONNX 1 | 579.3 / 23.52 | 1,073.6 / 21.08 | 1,357.5 / 15.11 | 0.0% / 0.0% | 676.3 | 103.1% |
| Improved split 1+1, ONNX 1 | 759.1 / 16.23 | 1,317.1 / 16.04 | 1,219.8 / 16.94 | 0.0% / 0.0% | 763.2 | 65.9% |
| Improved shared 4, ONNX 1 | **459.5 / 33.37** | **812.3 / 28.99** | **826.0 / 20.19** | 0.0% / 0.0% | 297.5 | 148.7% |
| Improved split 3+1, ONNX 1 | 557.9 / 26.67 | 834.3 / 25.67 | 1,103.7 / 18.54 | 13.5% / 10.0% | 318.0 | 156.7% |
| Improved shared 4, ONNX 2 | 434.6 / 31.51 | 724.1 / 27.49 | 1,201.2 / 15.86 | 0.0% / 0.0% | 200.7 | 212.3% |

**Best throughput tradeoff on this host: four shared workers with one ONNX thread per model.** At 8/16 mixed clients it delivered 33.37/28.99 successes per second, versus 23.52/21.08 with the improved two-worker shared pool. Two ONNX threads lowered successful P95 at 8 and 16, but gave up goodput and used more CPU at both levels; its 32-client P95 and goodput were worse. Split 1+1 reduced classifier wait but became privacy-worker-bound. Split 3+1 introduced privacy-side backpressure at 8 and 16 despite an equal total capacity. Keep the default shared pool; try `analysis_workers = 4` on this class of host when sustained goodput matters and validate it on the intended workload.

Every improved cell demonstrated a bounded saturation burst and a subsequent successful request. At 32 sustained clients all variants rejected a material share of traffic. Four shared workers with one ONNX thread recorded 67.55% rejection, versus 80.54% for improved shared two; these are overload outcomes, not detector failures. The highest sampled working set among the tested mixed configurations was about 613 MiB including the fixture and client. A long-duration soak and independent load-generation host were not run.

## Validation checks

Ruff lint passed; all 87 Python files passed Ruff formatting; strict MyPy passed for all 29 source files. **135 tests passed** (30.90 s), including the 22 added Phase 1.5 cases. The suite covers projected original offsets, exact structured credentials and card spans, negative numeric/technical examples, category precedence, message separation, native overload/cancellation, split-pool isolation/shutdown, and finite ONNX BIO decoding. The prior policy and provider tests passed too. These results show the exercised privacy invariants held; they do not guarantee detection on arbitrary production inputs.

Both evaluated corpus checksums matched the frozen files before and after treatment. Each recorded mixed-load trial completed its planned client schedule, observed native/admission maxima within the configured bounds, and completed recovery. No model weights or runtime secrets are included in the measurement archive.

### Container regression

The final source built in the existing Dockerfile (image ID `sha256:639839b6344216d7477b5ca97982321f7572ad4d713f74f5e1c764a3756a5002`). The container used an internal-only network and no published ports. Readiness, authentication, configuration, buffered and streaming inference, sanitized outbound payloads and graceful shutdown passed. It recorded three sanitized upstream mock calls and exited 0. The final cgroup working-set samples were **591.5 MiB idle** and **593.8 MiB after the probe**, comparable to Phase 1's final idle 590.5 MiB. These samples are not a max-memory or soak guarantee.

The improved 32-client reference run exposed every rejection as the safe `analysis_overloaded` code: 217 buffered HTTP 503 responses and 175 SSE errors after HTTP 200 headers. The archive's 21 evidence-entry checksums were verified after packaging.
