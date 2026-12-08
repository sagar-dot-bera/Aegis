# Aegis — Engineering Improvement Plan

## Instructions for the implementation agent

Review the existing Aegis repository before making changes. This plan is based on static inspection of `main` at commit `7d5901048315bf308aa6aabea8fe5102de0d9918`. Check whether each finding still applies to the current checkout. Preserve existing functionality, tests, API compatibility where practical, and architectural boundaries. Implement changes incrementally with regression tests. Do not claim benchmark results or security guarantees without evidence.

Aegis is a lightweight, self-hosted, privacy-aware inference gateway. Retain the modular monolith and hexagonal architecture, Python/FastAPI, ONNX Runtime, Horizon PII Redactor Small, Microsoft Presidio, Tamarillo Prompt Complexity Router Tiny EN, and NVIDIA NeMo Switchyard. English is the officially supported V1 language. CPU inference, privacy-first routing, developer-supplied provider credentials, and low deployment overhead remain core constraints.

## P0 — Eliminate redundant privacy inference

**Relevant files:** `src/aegis/application/parallel_analysis.py`, `routing.py`, `guarded_execution.py`, `privacy.py`, `src/aegis/domain/contracts.py`.

The reviewed implementation performs privacy sanitization inside `ParallelAnalysis.analyze`, uses the sanitized request for Switchyard, then passes the original request to `GuardedExecutor.execute` or `stream`, which sanitizes again. Retries and fallback may repeat detection and generate new placeholders. This defeats part of the concurrency optimization.

- Introduce an immutable, internally constructed `PreparedInferenceRequest` (or equivalent) containing sanitized messages, request identity, effective privacy policy and relevant preparation metadata.
- Run privacy detection once per request, concurrently with the local Tamarillo classifier where applicable. Reuse the sanitized payload for routing, non-streaming execution, streaming, retries and fallback.
- In lowest-cost mode, prepare the request once without loading or invoking the classifier. Skip unnecessary classification when only one eligible route exists, provided this does not bypass privacy enforcement.
- Keep the final authorization boundary inside the guarded executor. Validate the prepared request's context, policy and permitted destination immediately before every outbound attempt. Do not expose an unchecked path accepting arbitrary payloads as prepared requests.
- Ensure the provider adapter serializes only the approved payload; re-evaluate if a provider transformation introduces new untrusted content or changes privacy-relevant fields. Never reuse a prepared request across clients or incompatible policies.
- Preserve auditing, placeholder restoration, failure behavior and streaming semantics.

**Acceptance:** Instrumented detector tests demonstrate one preparation pass per request (one detection pass per message/window as needed), independent of retries/fallback, for both streaming and non-streaming routes. No unauthorized outbound calls occur. Compare end-to-end latency before and after the change.

## P0 — Entity-level privacy policy engine

**Relevant files:** `application/privacy.py`, `adapters/http.py`, `domain/contracts.py`, `application/routing.py`.

The reviewed HTTP layer constructs a global policy before entity detection. A single sanitization action is applied across detected spans. Separate detection, policy evaluation, sanitization and destination eligibility.

- Support configurable rules by canonical entity category, with explicit default behavior and documented precedence. Example (illustrative schema):

```toml
[privacy.rules]
PERSON = "tokenize"
EMAIL = "tokenize"
PHONE = "tokenize"
API_KEY = "redact"
PASSWORD = "block"
CONFIDENTIAL = "local_only"
```

- Verify actual Horizon and Presidio labels; normalize them to stable canonical categories rather than assuming the example labels exist.
- Support allow, redact, tokenize, local-only and block. Intersect all applicable destination constraints; blocking wins and redaction takes precedence over reversible tokenization for overlapping spans. Treat unknown categories conservatively according to explicit configuration.
- Preserve all contributing entity categories and detector evidence during overlap merging; do not replace meaningful categories with only `OVERLAP`.
- Evaluate global policies, application policies, explicit sensitivity labels and entity-level rules consistently. Recompute candidate eligibility after detection and policy evaluation. Explicit labels must protect confidential content that automatic PII detection cannot reliably identify.
- Fail closed on detection, policy or preparation failure. Routing and fallback must never override privacy decisions.
- Maintain backward compatibility with existing global TOML settings or document a migration.

**Acceptance:** Tests cover mixed entity actions, overlapping credentials and names, unknown categories, empty destination intersections, local-only routing, explicit confidentiality labels, and blocked requests with zero outbound attempts.

## P1 — Concurrency, cancellation and resource management

**Relevant files:** `application/parallel_analysis.py`, `application/routing.py`, `adapters/http.py`, `adapters/horizon.py`, `adapters/tamarillo.py`.

The two local models currently use a shared two-thread executor and one ONNX intra-op thread per model. A thread pool limits active workers but does not by itself bound pending submissions. Cancellation of an awaiting coroutine may not stop native inference.

- Keep Horizon and Tamarillo concurrent within the trusted local environment. Preserve the synchronization barrier before security-critical routing. An external classifier, if supported later, must receive only privacy-approved content.
- Reuse preloaded ONNX sessions. Make worker count, per-model intra/inter-op threads, maximum active inference jobs, pending queue capacity, analysis deadlines and input limits configurable. Choose conservative CPU defaults.
- Bound admission and queueing, including work submitted after cancellations or timeouts. Return documented overload responses rather than accepting unlimited pending work.
- Hold native-work permits until the underlying inference job actually completes; distinguish coroutine cancellation from native job termination. Release permits reliably on errors and shutdown.
- On privacy failure, prevent all further routing and outbound execution; stop awaiting classification when safe while keeping any still-running native work accounted for.
- Avoid blocking the event loop with substantial synchronous tokenization, regex or Presidio processing. Profile before moving work to executors; do not introduce unbounded parallelism.
- Add request-body byte limits before full parsing, as well as message count, character and token/workload limits. Do not silently truncate privacy inspection and then transmit uninspected content.
- Benchmark shared versus separate bounded executors and different thread allocations. Avoid multiprocessing/model duplication unless measurements justify it.

**Acceptance:** Stress tests exercise queue saturation, concurrent requests, cancellation, timeouts, shutdown and resource permit accounting. Report latency and throughput for sequential and concurrent analysis under different CPU budgets. Ideal parallel latency is approximately max(privacy, classifier) plus overhead, not a guaranteed result.

## P1 — Make model replacement genuinely configurable

**Relevant files:** `adapters/http.py`, `adapters/horizon.py`, `adapters/tamarillo.py`, `application/ports.py`, `scripts/download_model.py`.

Startup directly constructs the two selected adapters, and their checksums are hardcoded. Changing a directory is not sufficient to support arbitrary models.

- Introduce a local analysis model registry/factory (distinct from the upstream inference provider registry) and adapter contracts for detector and classifier implementations.
- Keep Horizon PII Redactor Small and Tamarillo Tiny EN as defaults, with Microsoft Presidio, ONNX Runtime and NeMo Switchyard retained.
- Define validated manifests with model identity, pinned revision, artifact paths and SHA-256 digests, tokenizer, label mappings, input/output signatures, context limits, license/attribution and compatible adapter type.
- Support adapter-specific configuration and thread settings. Do not pretend arbitrary ONNX files are interchangeable: tokenization and output decoding must match each architecture.
- Verify artifacts at startup, reject unsupported signatures, preserve fail-closed readiness, and document safe replacement procedures.

Illustrative configuration:

```toml
[models.privacy]
adapter = "horizon"
path = "models/horizon"
threshold = 0.5
threads = 1

[models.classifier]
adapter = "tamarillo"
path = "models/tamarillo"
threads = 1
```

**Acceptance:** Tests demonstrate replacing adapters through configuration without modifying the application/domain layers; invalid artifacts fail safely. Preserve pinned default artifact verification and license notices.

## P1 — Improve routing classification and Switchyard calibration

**Relevant files:** `adapters/tamarillo.py`, `adapters/switchyard_router.py`, `application/parallel_analysis.py`, `application/routing.py`, `scripts/evaluate_routing.py`.

The reviewed classifier returns `weights[0] / weights.sum()` from three logits. The Switchyard bridge maps `1 - score` to `p_solve`. This is an operational proxy, not a calibrated probability that an efficient model will solve a task.

- Verify the pinned Tamarillo model's actual label mapping and output contract; preserve the complete probability distribution and uncertainty in a normalized result type.
- Make routing thresholds configurable and validate them at startup. Calibrate them against held-out downstream outcomes, not just prompt complexity labels. Distinguish complexity from provider-specific capability.
- Handle the classifier's 2,048-token truncation explicitly. Detect long/truncated input, consider the latest user task and conversation context, and use a conservative routing fallback when the signal is unreliable.
- Consider task capabilities, context windows, streaming support, eligible destinations and uncertainty before choosing an efficient versus capable model. Never allow cost or classification to override hard privacy or compatibility constraints.
- Preserve real Switchyard integration, validate its selected IDs, and document how the local classifier verdict is translated. Keep the fallback deterministic and authorized. Avoid custom model training for V1.

**Acceptance:** Tests cover label interpretation, invalid/nonfinite logits, uncertain predictions, truncation, threshold boundaries, missing classifier results and unauthorized router outputs. Publish held-out routing results with a clear cost-quality trade-off.

## P1 — Token-aware cost optimization

**Relevant files:** `application/routing.py`, `adapters/http.py`, `application/telemetry.py`.

The current registry sorts by `input_price + output_price`, which is a comparison weight rather than a workload-specific estimate.

- Estimate input tokens from the prepared outbound payload using provider-appropriate tokenizers or explicitly documented approximations. Estimate output tokens from task class, configured defaults or supported request limits.
- Estimate candidate cost in a consistent currency:

  `estimated_cost = (input_tokens * input_cost_per_million + estimated_output_tokens * output_cost_per_million) / 1_000_000`

- Account for context-window limits and model capabilities before cost ranking. Distinguish unknown pricing from zero cost and provide explicit fallback behavior.
- Preserve privacy and quality constraints as hard eligibility gates; optimize costs only within eligible models/tiers. Keep the existing deterministic price-weight mode if useful for compatibility.
- Compare estimated with provider-reported costs, record estimation error and usage coverage. Account for retries and ambiguous failures as potentially billable; do not label incomplete usage as total actual cost.

**Acceptance:** Tests demonstrate different model choices for input-heavy versus output-heavy tasks, unknown prices, context constraints and privacy restrictions. Evaluate savings using real paired measurements.

## P1 — Improve hybrid privacy detection robustness

**Relevant files:** `adapters/detection.py`, `adapters/presidio_detection.py`, `adapters/horizon.py`, `application/privacy.py`.

- Improve Unicode and whitespace normalization with a correct reversible mapping from normalized spans to original character offsets. Character-wise NFKC does not cover every normalization interaction; test composition, expansions, combining marks and zero-width characters.
- Scan original and normalized variants where justified. Feed normalized text to Horizon only if offset handling and evaluation demonstrate benefit; avoid unnecessary duplicated inference.
- Add narrowly scoped recognizers for obfuscated emails, structured JSON/key-value credentials, API keys, passwords, and applicable regional identifiers in English text. Use validation/checksums where appropriate and track false positives.
- Test typos, inconsistent case, international names written in Latin script, unusual spacing, application logs and mixed formatting. Do not promise multilingual coverage merely because Horizon supports multiple languages.
- Validate BIO/subword decoding, finite logits/confidence values, overlapping token windows and entity coverage across window boundaries. Preserve original category evidence when merging spans.
- Consider conversation-level detection for sensitive information split across messages, with explicit separator handling and reversible offsets back to each message. Avoid accidentally redacting role metadata or changing message semantics.
- Reject payloads the supported privacy pipeline cannot inspect safely. Automatic PII detection remains probabilistic and is not a complete confidentiality guarantee.

**Acceptance:** Regression fixtures and held-out annotated examples measure entity-level and character-level precision/recall/F1, leakage and over-redaction, including noisy English, long inputs and boundary cases.

## P1 — Build a reproducible evaluation and benchmarking suite

**Existing scripts:** `scripts/evaluate_detection.py`, `evaluate_routing.py`, `evaluate_outcomes.py`, `benchmark_local_models.py`.

The current latency benchmark uses one synthetic prompt and five warm runs. The outcome evaluator consumes supplied measurements. Extend these rather than replacing useful existing infrastructure.

### Privacy evaluation

- Build a representative annotated dataset using synthetic or appropriately licensed/de-identified examples. Include clean and noisy English, international names, credentials, structured text, long conversations and explicit negative examples.
- Measure per-category and overall entity-level and character-level precision, recall and F1, leakage rate and over-redaction. Compare Horizon-only, deterministic-only and hybrid detection.
- Separate development/calibration data from held-out evaluation. Record dataset provenance, model revisions and thresholds.
- Test deterministic policy violations and cross-request isolation separately from probabilistic detection accuracy.

### Routing and quality evaluation

- Compare always-capable, always-efficient, deterministic rule-based and Tamarillo + Switchyard strategies on the same representative workload.
- Use appropriate task metrics (e.g., exact match or unit-test success where applicable) and documented quality rubrics for open-ended tasks. Control model settings and evaluate the effect of sanitization on response quality.
- Generate paired downstream quality, usage and cost measurements through an opt-in provider evaluation harness with explicit budget limits and non-sensitive prompts. Do not require paid API calls in normal CI.
- Sweep routing thresholds on calibration data; report held-out cost-quality curves, quality retention and cost reduction relative to the always-capable baseline. Include uncertainty and usage coverage where feasible.

### Performance and resource evaluation

- Compare sequential, original concurrent (if reproducible), and optimized concurrent execution. Include full gateway preparation and mock-provider overhead, not only isolated ONNX calls.
- Measure P50/P95/P99 latency, queue wait, individual model inference times, sanitization, routing, end-to-end latency, time to first token, throughput, CPU utilization, cold start, idle/peak RAM, and image/model artifact size.
- Vary prompt length, conversation length, request concurrency and CPU thread allocation. Use adequate repetitions, warm-up, consistent hardware, and report machine specs and software versions.
- Export machine-readable results and generate reproducible charts/tables. Document benchmark commands and methodology in the README or dedicated benchmark docs.

**Acceptance:** Repeatable evaluation commands, datasets, results and a documented methodology. No invented measurements. The prior illustrative 80/40 ms example and cost-quality curve are not observed results. Treat any previously proposed performance/quality targets as goals, not achievements.

## P1/P2 — Additional backend, security and developer experience improvements

| Improvement | Implementation direction |
|---|---|
| Multiple application API keys | Add application identity, per-application policies, usage limits and revocation; authenticate before trusting application identifiers. Store keys securely and never log them. Keep single-key setup simple. |
| Request-scoped vault cleanup | Clear reversible mappings after request/stream completion, failure or cancellation; retain TTL cleanup as a safety net. Do not clear before response reconstruction is complete. |
| Stable placeholders | Reuse a collision-resistant placeholder for the same entity/value within one request when appropriate; never share mappings across clients. Preserve streaming reconstruction and consider prompt-injected placeholder text. |
| Provider circuit breaker | Implement closed/open/half-open states with bounded probe concurrency, configurable recovery and clear process-local semantics. |
| Retry classification | Distinguish transient network/429/5xx failures from permanent authentication, invalid request and unsupported-response failures. Respect deadlines, Retry-After where appropriate, and backoff/jitter. Document potential duplicate charges. Never retry after streaming output is emitted. |
| Local private inference | Support explicitly trusted local HTTP endpoints and optional authentication for private servers such as local model runtimes. Keep HTTPS and appropriate authentication for external providers. Bind trust to validated endpoint configuration, restrict redirects and avoid SSRF or destination-label spoofing. |
| Startup diagnostics | Report safe, actionable readiness failure codes for missing artifacts, invalid configuration and provider initialization without leaking prompts, credentials or private paths unnecessarily. |
| Request limits | Enforce byte limits before JSON parsing, bounded admission and resource-aware token/character budgets. |
| SDK compatibility | Test real OpenAI-compatible SDK clients against streaming and non-streaming APIs. Document the supported text-only subset and handle standard finish reasons/usage fields correctly or explicitly reject unsupported features. |
| Architecture boundaries | Add dependency/import tests to prevent domain/application layers from depending on concrete provider/ONNX/Switchyard adapters. Split oversized HTTP composition code if it improves maintainability, without gratuitous restructuring. |
| Privacy-safe observability | Add bounded metrics for per-stage latency, queue depth, fallback, circuit state, detector counts and cost coverage without recording raw prompts, detected values or secrets. Maintain safe audit behavior and retention. |
| CI and release checks | Retain Ruff, mypy and pytest. Add targeted concurrency/property tests, pinned artifact integration smoke tests, container smoke tests and dependency/security checks where practical. |
| Developer onboarding | Provide a minimal TOML configuration, copy-paste quickstart, example local/cloud routing setup, documented policy semantics and troubleshooting. Keep deployment lightweight. |

## Recommended execution order

1. Establish regression tests and baseline measurements; fix redundant privacy inference and preserve the outbound authorization boundary.
2. Implement entity-level policies, category-preserving span merging and post-detection destination filtering.
3. Harden concurrency, cancellation, bounded queues and request resource budgets.
4. Introduce configurable model manifests and adapter factories.
5. Improve classifier output handling, Switchyard calibration and token-aware cost ranking.
6. Improve detector robustness and construct representative evaluation datasets.
7. Expand the evaluation harness, execute measured comparisons and publish reproducible results.
8. Improve vault lifecycle, provider resilience, application isolation, SDK compatibility, diagnostics and onboarding.

Evaluation fixtures and tests should be developed alongside each change rather than postponed to the end. Prioritize security invariants above latency improvements.

## Scope guardrails

Do not introduce microservices, Kubernetes, Kafka, managed cloud infrastructure, agent orchestration, a complicated dashboard, additional default ML models or custom training merely to increase feature count. Do not broaden the supported input formats or languages without corresponding privacy coverage and tests. Keep the current stack and self-hosted deployment model unless a measured requirement justifies a change.

## Definition of done

- Privacy inference is not redundantly repeated across routing and provider attempts.
- Privacy policies and destination authorization are enforced before every outbound call; deterministic policy and isolation regression tests pass.
- Concurrency remains bounded even under timeout, cancellation and overload.
- Default and alternative local model adapters have validated, reproducible configuration.
- Routing decisions are measurable, calibrated and cost-aware without sacrificing hard privacy constraints.
- Benchmarks demonstrate actual privacy accuracy, cost-quality trade-offs and gateway overhead, with limitations documented.
- Existing supported APIs and streaming behavior remain functional; all relevant tests and CI checks pass.
- Update README, configuration examples, API/operations documentation and benchmark instructions. Deliver a concise change summary, test results, measured benchmark results (or explicit reasons they could not be run), remaining risks and any deviations from this plan.

## Review provenance and limitations

Source: https://github.com/sagar-dot-bera/Aegis/tree/7d5901048315bf308aa6aabea8fe5102de0d9918

This plan reflects a static repository review. The application, test suite, ONNX artifacts and live providers were not executed during that review. Configuration names and interface shapes proposed here are suggestions, not existing features. Verify them against the current code and model contracts before implementing. No repository changes were made as part of the review.
