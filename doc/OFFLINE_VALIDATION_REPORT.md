# Aegis Phase 1: offline validation report

## Executive summary

The CPU-only validation exercised the production privacy detectors, Tamarillo, native Switchyard, the full HTTP gateway and the Docker image without external inference. The measured hybrid covered **93.67%** of annotated sensitive characters overall, missing the 95% objective; it reached **97.38%** on clean examples and **91.44%** on noisy examples. A hard failure or measured miss is not treated as proof of safety. Deterministic policy tests ask whether Aegis handles **known** detections correctly; they are separate from detector recall.

The [reproduction guide](../benchmarks/README.md), [dataset provenance](../benchmarks/datasets/PROVENANCE.md), [charts](../benchmarks/results/charts/) and [checksummed raw results](../benchmarks/results/measurements.zip) accompany this report. All cost figures in the tests are simulated arithmetic, not actual spend or savings.

## Method and environment

- Host: Windows 11 build 22631; 13th Gen Intel Core i5-13450HX (Intel64 Family 6, Model 183, Stepping 1); 10 physical cores, 16 logical CPUs, 15.69 GiB physical RAM; Python 3.13.5 and ONNX Runtime 1.32.0. The Docker build used Linux, Python 3.13.18, and the same pinned ONNX Runtime.
- Models: Horizon `d68e6d89698de9bd91c1dadc49d16479024b7213` and Tamarillo `1a6c1f8b5bafee6516dff9408c8616291c91deb5`; all six artifact SHA-256 hashes and the `20261208` seed are in run metadata. The production adapters explicitly selected `CPUExecutionProvider`. Registry/model and certificate setup was separate from inference.
- Datasets: 1,100 synthetic privacy requests (220 calibration, 880 held out) and 517 English complexity tasks (132 calibration, 385 held out), generated before scoring. Privacy was split by scenario family; routing used disjoint template variants and subject values across splits. Shared fixtures, familiar topics and limited template diversity mean these are **engineering validation sets**, not a population or an external training-overlap audit. No public dataset rows were evaluated: the 200k license is conditional and independence from the ai4privacy training family was not established. See provenance for details and the annotated JSON format.
- Percentiles below are linear interpolations of recorded samples, not confidence intervals. Model timings are warmed. Windows memory is sampled process working set; Docker memory is the daemon's cgroup working-set sample. These scopes are not interchangeable.

## Privacy detection

| Configuration | Character precision | Character recall | Character F1 | Typed exact P / R | P95 latency |
|---|---:|---:|---:|---:|---:|
| Regex / deterministic | 89.43% | 64.46% | 74.92% | 58.32% / 37.78% | 0.08 ms |
| Presidio + custom patterns | 90.40% | 71.76% | 80.01% | 61.91% / 43.89% | 0.33 ms |
| Horizon | 96.72% | 73.59% | 83.58% | 18.18% / 21.56% | 58.82 ms |
| Full hybrid | 90.43% | 93.67% | 92.02% | 29.54% / 37.22% | 59.10 ms |

Presidio here means Aegis's existing Presidio pattern and deny-list recognizers with Unicode normalization, not a separately downloaded spaCy analyzer. The Presidio + patterns arm reuses the deterministic baseline. Latency sums detector calls in the arm and the merge step; the runner does not measure HTTP, vault restoration or lockstep gateway scheduling. Horizon dominates detector compute. See [pipeline comparison](../benchmarks/results/charts/privacy-pipelines.svg).

The calibration grid compared Horizon thresholds .30, .50, .70 and .90 in the hybrid. Calibration character F1 was 91.56%, 91.07%, 90.78% and 89.67%, respectively. **Recommend .30 for follow-up testing on this workload**, not as a new production default: the overall recall objective still failed and the corpus is synthetic.

For the hybrid, 6.33% of annotated sensitive characters were uncovered, and 15.91% of requests had at least one uncovered annotated character. The detector marked 1.23% of non-sensitive characters and flagged 11.25% of negative requests. Typed exact-match Jaccard (intersection / union of typed spans) was 19.72%; all typed predicted spans exactly matched the annotation set on 30.11% of requests. Horizon's `PERSON`, `STREET_ADDRESS` and `CREDIT_CARD` labels are mapped to corpus equivalents. `SECRET` is not treated as an exact typed `API_KEY`: its broad taxonomy differs. Overlap-merged categories are scored as they reach privacy policy. A detected overlapping span can cover the full secret even when neither its type nor extent exactly matches gold.

| Hybrid held-out slice | Requests | Character precision | Character recall | P95 latency |
|---|---:|---:|---:|---:|
| Clean | 336 | 91.39% | 97.38% | 56.77 ms |
| Noisy | 544 | 89.83% | 91.44% | 60.17 ms |
| Entity crosses actual first Horizon window | 24 | 96.38% | 95.73% | 1,214.91 ms |
| Multi-message | 100 | 93.90% | 96.84% | 66.38 ms |

| Category | Typed exact precision | Typed exact recall | Sensitive characters covered |
|---|---:|---:|---:|
| Name | 27.69% | 33.75% | 92.76% |
| Email | 28.63% | 28.85% | 99.79% |
| Phone | 14.29% | 28.75% | 90.60% |
| Street address | 77.65% | 82.50% | 89.24% |
| Payment card | 98.18% | 67.50% | 86.73% |
| Password | 0.00% | 0.00% | 93.91% |
| API key | 0.00% | 0.00% | 82.88% |
| Configured confidential phrase | 92.65% | 78.75% | 92.04% |

[Per-category chart](../benchmarks/results/charts/privacy-categories.svg). Representative held-out failures:

- `pii-0368` and `pii-0941`: the annotated credential values were fully covered; the matches also included their field labels, costing exact-match precision and recall. Broad `SECRET` evidence further affects typed scores.
- `pii-0152` and `pii-0829`: unusual whitespace split an annotated email, and a sandbox card left all 19 annotated characters uncovered in one incident record. Investigate applying offset-preserving normalization to numeric recognizers and segment boundaries; do not globally delete whitespace.
- `pii-0810` and `pii-0142`: a misspelled configured phrase was not detected; a mixed-case name was only partly covered. If fuzzy confidential matching is needed, test it on independent negative examples before enabling it. Evaluate coverage on human-authored English before deploying broader rules.

## Offline classifier and routing

Three-way accuracy was **63.90%**, macro F1 **0.531**, weighted F1 **0.509** on the 385 held-out prompts, counting oversized abstentions as incorrect for classification. Latency was **10.91 ms P50 / 768.21 ms P95 / 1,306.17 ms P99** over all task lengths. Native Switchyard received only local scores and synthetic candidate IDs; all tested decisions agreed with the score rule or conservative fallback. All 10 inputs above the real 2,048-token limit abstained and routed to the capable tier.

| Rubric class | Predicted strong | Moderate | Weak | Oversized | Precision | Recall |
|---|---:|---:|---:|---:|---:|---:|
| Strong | 140 | 0 | 0 | 0 | 66.99% | 100.00% |
| Moderate | 69 | 1 | 60 | 10 | 100.00% | 0.71% |
| Weak | 0 | 0 | 105 | 0 | 63.64% | 100.00% |

Confidence was not treated as probability of downstream success. On held-out inputs that produced a score, the bins `[.3,.4), [.4,.5), …, [.9,1]` counted 10, 100, 35, 47, 38, 88 and 57; ten oversized prompts had no score. See the [confusion matrix](../benchmarks/results/charts/classifier-confusion.svg) and [16-cell calibration threshold comparison](../benchmarks/results/charts/classifier-thresholds.svg).

| Routing policy | Strong threshold / minimum confidence | Incorrect efficient among moderate + strong | Efficient among weak | Low-confidence fallback / all fallback |
|---|---:|---:|---:|---:|
| Calibration-selected (weighted ranking) | .30 / .40 | 21.43% | 92.38% | 2.60% / 5.19% |
| Current default | .30 / .50 | 10.00% | 33.33% | 28.57% / 31.17% |

The calibration criterion costed false-efficient selections at twice the missed weak-tier benefit; held-out errors remained concentrated in the moderate class. **Do not lower the default confidence floor based on this corpus.** If intentionally optimizing to avoid misrouting, test more moderate inputs and require a maximum incorrect-efficient rate when selecting thresholds. No actual upstream responses, quality or provider-specific probabilities were measured.

## Deterministic privacy, reliability and model replacement

No deterministic privacy policy violation or cross-request restoration was observed in the executed cases. This is an observed result for the tested cases—not a promise about every input or the ML detector's coverage.

| Area | Evidence exercised |
|---|---|
| Policy and outbound payload | Recording fixtures inspect actual destination and payload for BLOCK, REDACT, TOKENIZE and LOCAL_ONLY in both modes. Overlapping category evidence preserves restrictions; global TOKENIZE does not override entity REDACT or LOCAL_ONLY. Explicit block and unauthorized targets cannot reach an outbound attempt. |
| Fail closed and isolation | Detector failure and timeout yield no outbound request. Invalid or failing classification chooses only eligible candidates. Prepared request integrity and context are validated; mappings are cleared on completion and cancellation. Hypothesis sent 100 deterministic stream partitions, including cross-context checks; the existing suite also checks every two-fragment split. Error responses, metrics, audit and Docker logs contain no fixture secret. |
| Bounded reliability | Admission and native executor capacity, including cancellation while work is still running, are tested. Retries and authorized fallback reuse the prepared payload. Tests cover transient and permanent failures, HTTP 429, circuit open / half-open / recovery, and no second provider attempt after partial stream output. |
| Routing and cost | Native efficient/capable selection, privacy and role eligibility, context fit independently of price-weight mode, token-aware ordering, unknown prices ordered last, decimal usage arithmetic and buffered/streamed usage. Example synthetic cost: (1,200 × 1.25 + 500 × 4.30) / 1,000,000 = 0.00365 configured units. This is not billed cost. |
| Replaceability and readiness | Default adapters initialized in Docker; a registered custom detector factory works. Manifest parsing, pinned checksums, missing/corrupt files, incompatible ONNX contract, invalid label mapping, and safe readiness failure are tested. New architectures, tokenizers/label semantics or I/O signatures require a compatible Python adapter and explicit registration; configuration and a manifest do not dynamically create adapters, and built-in constructors keep their pinned artifact/label contracts. |

[Offline regression tests](../tests/test_offline_validation.py), [recording HTTP fixture tests](../benchmarks/tests/test_mock_provider.py), [chunking properties](../benchmarks/tests/test_stream_properties.py), and the repository's existing integration tests record these cases.

**Confirmed code fixes.** Initial formatting and source-only MyPy found a formatting issue in the context-window regression and a variable typing error in parallel analysis; both were corrected. Direct guarded calls accepting raw requests now clear their own token mappings on normal exit, cancellation and stream closure. Already-prepared requests retain routing-owned cleanup, so retries do not repeat detection or lose the mapping early. Context-window gating in price-weight mode is covered in both execution modes. Reported detection limitations above are not overrides to the privacy policy.

## Sequential versus concurrent inference

All five worker/thread configurations were measured with a fixed public project note and a synthetic contact, using actual tokenizer lengths. Horizon token lengths were 31, 127, 255, 511, 1,023, 2,047 and 3,071 for the seven Tamarillo sizes. Each run measured sequential, concurrent, Horizon-only and Tamarillo-only on the same sessions and input. Order was shuffled per iteration, with two warm-up repetitions per mode/size. There were 100 measurements per mode at 32 tokens and 25/16/10/6/6 at 128/256/512/1,024/2,048 tokens; long measurements are reduced because each group approaches multiple seconds per observation on this CPU. At 3,072 tokens three observations measured Horizon and classifier rejection separately. Upper percentiles at low sample counts are descriptive, not stable tail estimates. Background host activity was not controlled as on a dedicated machine; short fixture preflights and checks overlapped part of the matrix.

The following is the 2-worker / 1-ONNX-thread run. [The speedup chart](../benchmarks/results/charts/concurrent-inference.svg) compares all configurations; the archive contains mean, P50/P95/P99, CPU time, throughput and sampled peak memory for each cell.

| Tamarillo tokens | Sequential P50 / P95 / P99 (ms) | Concurrent P50 / P95 / P99 (ms) | Horizon / Tamarillo standalone P50 (ms) | Concurrent pairs/s |
|---:|---:|---:|---:|---:|
| 32 | 56.88 / 68.17 / 72.04 | 43.57 / 53.94 / 64.55 | 42.36 / 13.80 | 22.54 |
| 128 | 170.06 / 191.64 / 192.41 | 132.42 / 150.86 / 153.99 | 131.60 / 40.25 | 7.45 |
| 256 | 345.20 / 359.05 / 365.22 | 268.92 / 317.42 / 331.61 | 267.53 / 83.56 | 3.62 |
| 512 | 1,012.73 / 1,139.26 / 1,165.23 | 756.70 / 953.00 / 997.54 | 741.10 / 250.75 | 1.30 |
| 1,024 | 1,896.01 / 1,915.17 / 1,917.98 | 1,505.21 / 1,529.57 / 1,530.37 | 1,420.12 / 497.16 | 0.66 |
| 2,048 | 4,679.37 / 5,493.09 / 5,546.49 | 3,527.62 / 3,982.00 / 4,072.84 | 3,208.59 / 1,563.45 | 0.28 |

At 3,072 Tamarillo tokens the same configuration measured 4,697.00 ms median Horizon latency; Tamarillo rejected the incomplete input in 6.36 ms median without a partial verdict. The separate Switchyard experiment verified the capable-tier fallback, not just the tokenizer error.

Median speedup is sequential P50 divided by concurrent P50:

| Executor workers / ONNX threads | 32 | 128 | 256 | 512 | 1,024 | 2,048 |
|---|---:|---:|---:|---:|---:|---:|
| 2 / 1 | 1.31× | 1.28× | 1.28× | 1.34× | 1.26× | 1.33× |
| 2 / 2 | 1.29× | 1.30× | 1.25× | 1.32× | 1.15× | 1.25× |
| 2 / 4 | 1.31× | 1.29× | 1.23× | 1.20× | 1.11× | 1.16× |
| 4 / 1 | 1.31× | 1.28× | 1.24× | 1.23× | 1.26× | 1.30× |
| 4 / 2 | 1.33× | 1.28× | 1.19× | 1.20× | 1.22× | 1.27× |

Concurrency helped in every paired workload measured here; no same-configuration P50/P95/P99 regression was observed. This is a single pair in flight. Extra threads did not always help: at 32 tokens, moving from 2 workers / 2 threads to 2 / 4 raised concurrent P50 from 30.16 to 31.51 ms and process CPU from about 128% to 347% of one core. The 2 / 4 setting gave the fastest measured long-input P50, but consumed more CPU and narrowed the overlap speedup. Keep a two-worker default for a single pair; benchmark 2 ONNX threads on the actual multi-client workload before changing settings. Warmed model-only idle RSS ranged from 556.6 to 562.8 MiB; highest sampled RSS across configurations was 907.5 MiB. Horizon windowing and long Tamarillo inference dominate latency as length increases.

## Full gateway load

The production FastAPI routes and ONNX models handled actual loopback HTTP streaming and non-streaming requests. The same local HTTPS fixture accepted direct requests and calls from Aegis. It was configured for 25 ms response delay, a further 12.5 ms requested total sleep between streaming chunks, and synthetic 32/8 input/output usage. Six eight-second-or-longer closed-loop scenarios alternated the direct/gateway run order; short-burst, saturated-burst and recovery probes followed. Per-request processing overhead is ASGI handler wall time minus time awaiting the HTTP upstream adapter. Privacy and classification timings overlap; adding them would double-count parallel work. TTFT is the first nonempty SSE content received by the client. CPU and working set include the mock and driver, which shared the Windows measurement process; Docker has separate container memory samples.

| Concurrent clients | Direct success/s | Gateway success/s | Direct / gateway P95 end-to-end (ms) | Gateway-only P95 (ms) | Gateway P95 TTFT (ms) | Gateway overload |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 18.6 | 10.6 | 78.1 / 121.5 | 46.3 | 90.1 | 0.00% |
| 2 | 32.9 | 18.5 | 80.3 / 142.3 | 62.6 | 108.9 | 0.00% |
| 4 | 66.4 | 27.5 | 86.3 / 189.6 | 91.0 | 161.8 | 0.00% |
| 8 | 129.6 | 32.9 | 90.7 / 300.4 | 213.7 | 278.6 | 0.00% |
| 16 | 189.6 | 36.0 | 160.3 / 540.3 | 456.1 | 518.8 | 0.00% |
| 32 | 77.3 | 23.1 | 1,422.6 / 1,279.0 | 685.8 | 1,168.3 | 68.09% |

Latency/TTFT are for successful requests; throughput is not offered traffic. At 32 clients the gateway attempted 611 requests and completed 195; all 416 failures were tagged as overload by the benchmark instrumentation. For streaming, the public response currently surfaces generic `stream_failed` instead of a distinct overload code (195 of the 416 errors). The direct fixture at 32 clients completed 636 of 637 requests; one transport/protocol error occurred in the co-hosted harness. Do not interpret the lower *successful* gateway P95 than the direct run at 32 clients as a speed advantage: the gateway rejected most attempts, while the direct test did not. See [throughput](../benchmarks/results/charts/gateway-throughput.svg), [tail latency](../benchmarks/results/charts/gateway-tail-latency.svg) and [CPU/memory](../benchmarks/results/charts/gateway-resources.svg).

| Stage P95 | 1 client | 8 clients | 16 clients | 32 clients |
|---|---:|---:|---:|---:|
| Admission queue | 0.01 ms | 0.02 ms | 270.89 ms | 458.09 ms |
| Privacy preparation | 43.72 ms | 202.98 ms | 216.54 ms | 147.87 ms |
| Classification | 16.54 ms | 95.85 ms | 90.49 ms | 57.83 ms |
| Switchyard selection | 0.01 ms | 0.01 ms | 0.01 ms | 0.01 ms |
| HTTP adapter wait | 74.89 ms | 90.11 ms | 89.86 ms | 292.54 ms |

Privacy/native executor work was the first bottleneck: P95 queue admission stayed near zero at 8 clients while privacy time rose to 202.98 ms. At 16 and 32 clients, waiting for admission also contributed hundreds of milliseconds. The 150 ms P95 overhead objective was met on the single-client, mixed transport reference workload (46.3 ms) and at 2 and 4 clients; it was missed at 8 and above under these settings.

The eight-client burst finished 8/8. The 32-client burst returned 18/32 successes with 14 controlled rejections, followed by a successful recovery request. Observed high-water marks were 16 admitted requests and 16 outstanding native jobs, within configured caps of 16 (8 running + 8 pending) and 18 (2 workers + 16 pending). The native-cancellation regression covers jobs remaining accounted for after caller cancellation. Warmed host-gateway idle RSS was 565.0 MiB; the highest sampled working set across gateway profiles was 582.2 MiB. This shows bounded admission and recovery, not a long-duration memory-leak certification.

## Check history

| Check | Initial baseline | Final |
|---|---|---|
| Ruff lint | Passed | Passed |
| Ruff format | One existing test needed formatting; the in-progress corpus generator also needed formatting on this session's first check | 79 files formatted |
| MyPy (documented `src` scope) | One assignment-type error | Passed, 27 source files |
| Pytest | 86 passed | 113 passed, including the optional offline fixtures and Hypothesis suite (26.53 s) |

The original 86-test result and initial type/format findings were recorded in the preceding baseline run; this session repeated the 86-test source suite after those baseline fixes (86 passed in 23.12 s). A broad MyPy run over test and script files was not used as the project gate: CI defines strict MyPy for source only.

## Docker and offline deployment

Built the existing Dockerfile from the final working tree (baseline `e1ad173` plus the validation changes). Final image ID: `sha256:7e34306b53ef099e4c6534a2ad8b09fc4202d3ac058ba8955159a98ab9a58b52`. Dependency/model downloads were confined to the build. The running gateway and mock shared a Docker `--internal` network, with no published ports and no live cloud provider configured. An ephemeral trusted certificate let the real HTTPS adapter run without weakening certificate validation. Linux image probes passed health, readiness, auth, TOML/environment configuration, both local models, non-streaming and streaming inference, and safe error/metrics/log output. The recording mock saw three sanitized payloads. Shutdown completed with exit code 0; both fixtures and the network were removed.

Final gateway container samples were **590.5 MiB idle** and **593.1 MiB after the probe**. An earlier build/probe sampled 956.6 MiB at idle (about 1.003 decimal GB); the difference was not isolated, and these are daemon working-set snapshots, not process-private bytes or peak memory. Report the result as passing in the final run, not a guaranteed memory ceiling. The image advertises an Azure execution-provider name, but both production ONNX sessions requested CPU only; no Azure runtime integration was invoked. Offline deployment still needs the dependencies and model weights packed at setup, correct mounted secret/config paths, and HTTPS trust for the private mock/provider.

## Acceptance and follow-up

| Objective | Observed outcome |
|---|---|
| ≥95% PII recall | **Missed overall.** Hybrid character recall 93.67%; clean 97.38%, noisy 91.44%. Typed exact recall was not close to 95%. |
| Zero deterministic privacy violations and cross-request leakage | **Met in executed scenarios.** No policy violation or cross-request restoration was observed. |
| P95 gateway-only overhead <150 ms | **Met on the defined 1-client workload:** 46.3 ms. Missed at 8+ clients; 213.7 ms at 8 and 685.8 ms at 32. |
| Idle RAM <1 GB | **Met in final host and Docker samples.** Host gateway 565.0 MiB and final Docker 590.5 MiB. The earlier Docker sample was slightly above 1 decimal GB. |
| Concurrent inference benefit | **Observed.** Median 1.11×–1.34× vs sequential on the tested pairs; not guaranteed under multi-client contention. |
| Controlled saturation | **Observed.** Rejected excess work within admission bounds and recovered. Long-duration memory stability was not tested. |

1. Prioritize offset-safe normalization and exact span boundaries for card, phone and credential recognizers. Keep the comparison policy fixed and add independent test negatives before changing recognizer behavior.
2. Expand the moderate/ambiguous classifier set with independent authors and labels. Keep the default confidence floor until held-out false-efficient routing meets an explicit policy objective.
3. Profile native queue wait separately from model compute, tune worker/thread counts under mixed-request load, and make streaming overload distinguishable from other stream failures without exposing request content.
4. **Not executed:** external corpus scoring (license/overlap limitations), a long-duration soak or a separate-host load generator, and downstream response/cost experiments (excluded by Phase 1). Repeat the load and Docker resource measurements on a dedicated reference machine before making a production SLA claim.
