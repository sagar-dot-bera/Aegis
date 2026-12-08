# Aegis — Phase 1: Offline Validation Plan

## Objective

Validate the existing Aegis implementation through reproducible experiments, automated tests and performance benchmarks without connecting to any external generative LLM.

Use the existing local AI models:

- Horizon PII Redactor Small.
- Tamarillo Prompt Complexity Router Tiny EN.
- ONNX Runtime.
- Microsoft Presidio.
- NVIDIA NeMo Switchyard.

Use mock inference providers for all upstream inference operations.

Inspect the existing repository, tests and evaluation scripts before implementation. Extend existing functionality instead of duplicating it.

## 1. Existing Code Validation

Run all existing repository checks:

- Ruff linting.
- Ruff formatting checks.
- MyPy static type checking.
- Pytest unit and integration tests.

Identify failing tests, missing coverage and implementation regressions. Fix confirmed defects before conducting experiments.

Record the initial and final test results.

## 2. PII Detection Evaluation

Evaluate the effectiveness of the hybrid privacy detection pipeline.

### Dataset

Investigate publicly available annotated PII datasets, including ai4privacy/pii-masking-200k.

Verify dataset licenses, annotation formats and potential overlap with Horizon's training data. Do not present training-overlapping samples as independent evaluation results.

Create a separate curated dataset containing synthetic sensitive information and challenging English inputs.

Include:

- Personal names from different cultures.
- Email addresses.
- Phone numbers.
- Physical addresses.
- Payment card numbers.
- Passwords and API keys.
- Confidential terms.
- Typographical errors.
- Inconsistent capitalization.
- Unicode variations.
- Zero-width characters.
- Unusual whitespace.
- JSON and application logs.
- Long documents.
- Entities crossing tokenizer window boundaries.
- Sensitive information distributed across conversation messages.
- Negative examples containing no sensitive information.

Use only synthetic or appropriately licensed data. Never include real credentials or private personal information.

Aim for at least 1,000 annotated samples where practical.

### Experimental Configurations

Compare the following detection pipelines:

1. Regex and deterministic recognizers only.
2. Microsoft Presidio and custom patterns.
3. Horizon PII Redactor only.
4. Complete Aegis hybrid detection pipeline.

Optionally evaluate normalization enabled versus disabled to measure its contribution.

### Evaluation Metrics

Measure:

- Precision.
- Recall.
- F1-score.
- Entity-level exact-match accuracy.
- Character-level precision and recall.
- Sensitive character leakage rate.
- Percentage of requests containing residual sensitive information.
- Over-redaction rate.
- Per-category performance.
- Detection latency.

Evaluate clean and noisy inputs separately.

Test multiple Horizon confidence thresholds using a calibration dataset. Evaluate the selected threshold on a separate held-out test dataset.

Extend `scripts/evaluate_detection.py` where appropriate.

### Expected Deliverables

- Annotated evaluation dataset.
- Dataset preparation script.
- Reproducible evaluation runner.
- Per-category performance report.
- Comparison of detection configurations.
- Failure analysis with representative synthetic examples.
- Recommended detection threshold based on measured results.

The provisional recall target is 95% on explicitly supported PII categories. Report actual results even if the target is not achieved.

## 3. Offline Routing Classifier Evaluation

Evaluate Tamarillo independently of external generative LLMs.

Create or obtain a labeled English task-complexity dataset containing:

- Simple factual questions.
- Text classification.
- Information extraction.
- Summarization.
- Mathematical reasoning.
- Code generation.
- Code debugging.
- Logical reasoning.
- Complex instruction following.
- Ambiguous requests.
- Long-context requests.

Include approximately 500 diverse tasks where practical.

Define a consistent annotation rubric for:

- Weak model sufficient.
- Moderate or ambiguous complexity.
- Strong model needed.

Document that these labels represent estimated task complexity, not empirically verified downstream model capability.

Evaluate:

- Classification accuracy.
- Macro and weighted F1-score.
- Per-class precision and recall.
- Confusion matrix.
- Confidence distribution.
- Low-confidence fallback frequency.
- Incorrect efficient-tier selection.
- Long-input truncation handling.
- Classification latency.

Compare multiple classification thresholds on a calibration split and report results on a held-out split.

Test Switchyard integration using mock model candidates and verify that classifier outputs produce the expected routing decisions.

Do not claim actual cost savings, downstream response quality or calibrated provider-specific success probabilities during this phase.

Extend `scripts/evaluate_routing.py` where appropriate.

## 4. Concurrent Inference Benchmarking

Validate whether concurrent execution of Horizon and Tamarillo reduces local analysis latency.

Compare:

1. Sequential model execution.
2. Concurrent model execution.
3. Individual Horizon inference.
4. Individual Tamarillo inference.

Use the same model artifacts, input data and hardware for each comparison.

### Workloads

Evaluate multiple input sizes, measured using actual tokenizer lengths:

- Approximately 32 tokens.
- Approximately 128 tokens.
- Approximately 256 tokens.
- Approximately 512 tokens.
- Approximately 1,024 tokens.
- Approximately 2,048 tokens.

Evaluate longer privacy inputs separately and verify that oversized classifier inputs trigger the documented fallback.

### CPU Configurations

Experiment with:

| Executor workers | ONNX threads per model |
|---:|---:|
| 2 | 1 |
| 2 | 2 |
| 2 | 4 |
| 4 | 1 |
| 4 | 2 |

Adapt these configurations to the available hardware.

Perform warm-up runs followed by at least 100 measured repetitions per configuration where practical. Alternate or randomize execution order to reduce measurement bias.

### Metrics

Measure:

- P50 latency.
- P95 latency.
- P99 latency.
- Mean latency.
- Concurrency speedup.
- CPU utilization.
- Idle and peak RAM consumption.
- Throughput.

Record hardware specifications, operating system, model revisions, Python version and ONNX Runtime version.

Extend `scripts/benchmark_local_models.py`.

Do not assume concurrent execution is always faster. Identify workloads and CPU configurations where it helps or hurts performance.

## 5. Full Gateway Load Testing

Use a deterministic mock upstream inference provider.

The mock provider should support:

- Successful non-streaming responses.
- Successful streaming responses.
- Configurable response latency.
- Configurable token usage.
- Provider failures.
- Timeouts.
- Rate-limit responses.
- Interrupted streams.

Do not connect to external inference services.

Use Locust or another suitable load-testing framework to evaluate the complete gateway.

### Load Scenarios

Test concurrent clients at:

- 1
- 2
- 4
- 8
- 16
- 32

Include sustained workloads, short bursts and resource saturation scenarios.

### Metrics

Measure:

- Requests per second.
- End-to-end latency.
- Gateway-only processing overhead.
- Queue waiting time.
- Privacy analysis latency.
- Classification latency.
- Routing latency.
- Time to first token.
- Error rate.
- Overload rejection rate.
- CPU utilization.
- Peak memory consumption.

Compare the complete Aegis gateway against direct communication with the same mock provider.

Separate simulated upstream latency from gateway processing overhead.

Verify that bounded queues and executors prevent uncontrolled resource growth.

## 6. Privacy Enforcement and Security Testing

Build a recording mock provider that captures every outbound request.

Use synthetic sensitive information to verify the actual payload transmitted by Aegis.

### Policy Tests

Verify:

- BLOCK policies prevent outbound requests.
- REDACT policies remove detected sensitive values.
- TOKENIZE policies replace sensitive values with placeholders.
- LOCAL_ONLY policies restrict eligible destinations.
- Entity-level policies are correctly applied.
- Overlapping entity categories preserve stronger restrictions.
- Global and entity-level policy conflicts are resolved safely.
- Unauthorized providers never receive requests.
- Explicitly blocked requests remain blocked during fallback.

Use deterministic mock detectors for policy enforcement tests so that detector accuracy does not affect the verification of policy correctness.

### Failure and Isolation Tests

Verify:

- Privacy detector failure prevents transmission.
- Privacy detector timeout prevents transmission.
- Classifier failure triggers only authorized fallback.
- Invalid classifier output triggers safe fallback.
- Tampered prepared requests are rejected.
- Prepared requests cannot be reused across request contexts.
- Concurrent requests cannot restore each other's placeholders.
- Sensitive mappings are cleared after completion.
- Cancellation clears applicable sensitive mappings.
- Native inference capacity remains occupied until running work finishes.
- Provider retries reuse the prepared payload without repeating privacy detection.
- Unauthorized fallback is impossible.
- Streaming reconstructs placeholders split across arbitrary chunk boundaries.
- Sensitive values do not appear in logs, metrics, audit records or error responses.

Use property-based testing with Hypothesis where appropriate.

The acceptance criterion is zero deterministic privacy policy violations across the executed test scenarios.

## 7. Routing and Provider Reliability Testing

Use mock providers with different configured prices, capabilities, destinations and context windows.

Verify:

- Efficient and capable tier selection.
- Privacy-aware candidate filtering.
- Context-window filtering.
- Token-aware cost ordering.
- Missing pricing information handling.
- Low-confidence routing fallback.
- Retry behavior for transient failures.
- Permanent failure handling.
- Rate-limit response handling.
- Circuit breaker state transitions.
- Half-open circuit recovery.
- Streaming fallback restrictions.
- No fallback after partial response delivery.

Validate the mathematical correctness of cost estimation using synthetic token counts and configured prices.

Clearly label these as simulated cost tests, not evidence of actual inference cost reduction.

## 8. Model Replaceability Testing

Evaluate the existing LocalModelRegistry and ModelManifest implementation.

Verify:

- Default model initialization.
- Custom adapter registration.
- Manifest parsing.
- Artifact checksum validation.
- Rejection of invalid model artifacts.
- Rejection of incompatible ONNX signatures.
- Invalid label mapping handling.
- Missing artifact handling.
- Startup readiness behavior when dependencies fail.

Use lightweight mock adapters and small test artifacts where appropriate.

Identify which aspects of model replacement remain unsupported through configuration alone.

## 9. Docker and Offline Deployment Validation

Build and run the existing Docker image.

Model and dependency downloads during setup are permitted. After setup, run validation with external inference network access disabled.

Verify:

- Successful container startup.
- Model initialization.
- Health and readiness endpoints.
- Configuration loading.
- Authentication.
- Mock provider inference.
- Streaming responses.
- CPU-only execution.
- Memory consumption.
- Graceful shutdown.
- Secret-safe error reporting.

Use an isolated test network for communication between Aegis and the mock provider.

Document any deployment limitations discovered.

## 10. Benchmark Organization

Organize new evaluation code and results using the following structure where appropriate:

    benchmarks/
    ├── datasets/
    │   ├── privacy/
    │   └── routing/
    ├── runners/
    │   ├── privacy_eval.py
    │   ├── classifier_eval.py
    │   ├── concurrency_eval.py
    │   └── gateway_load_test.py
    ├── mocks/
    ├── configs/
    ├── results/
    ├── notebooks/
    └── README.md

Preserve the existing application architecture.

Reuse existing scripts and modules whenever possible rather than creating redundant implementations.

Store dataset provenance, checksums, model revisions, experiment configurations, random seeds and raw measurements.

Do not commit large datasets or model weights unnecessarily. Provide reproducible download and preparation scripts.

## 11. Results and Documentation

Create a consolidated `doc/OFFLINE_VALIDATION_REPORT.md` containing:

- Executive summary.
- Experimental methodology.
- Dataset descriptions and limitations.
- Hardware and software specifications.
- Privacy detection results.
- Classifier evaluation results.
- Sequential versus concurrent inference results.
- Gateway load-testing results.
- Security and policy testing results.
- Docker validation results.
- Identified bottlenecks.
- Confirmed defects.
- Recommended improvements.
- Remaining validation requirements.

Generate useful charts for:

- PII precision and recall by category.
- Detection pipeline comparisons.
- Classification confusion matrix.
- Classification threshold comparisons.
- Sequential versus concurrent inference latency.
- Throughput versus concurrent clients.
- Tail latency under load.
- CPU and memory consumption.

Every chart and reported metric must use actual measured data.

## 12. Provisional Acceptance Targets

Use these as engineering objectives, not mandatory claims:

| Metric | Target |
|---|---|
| PII recall | At least 95% on defined categories |
| Deterministic privacy policy violations | Zero |
| P95 gateway processing overhead | Below 150 ms on a defined reference workload |
| Idle RAM | Below 1 GB |
| Concurrent inference | Measurable benefit on supported workloads |
| Resource saturation | Controlled backpressure |
| Cross-request sensitive information leakage | Zero |

If a target is missed, report the result, investigate the cause and propose an improvement.

Do not manipulate datasets or experimental conditions to obtain favorable results.

## 13. Explicitly Excluded From This Phase

Do not perform:

- External generative LLM API calls.
- Paid inference.
- Live cloud provider integration.
- Downstream generated-answer evaluation.
- LLM-as-a-judge evaluation.
- Actual inference cost reduction experiments.
- Actual response quality retention experiments.
- Provider-specific routing threshold calibration using generated responses.
- Custom model training.
- Unnecessary architectural expansion.

These activities will be addressed in Phase 2.

## 14. Execution Order

1. Inspect the repository and run existing tests.
2. Implement missing regression and security tests.
3. Prepare privacy evaluation datasets.
4. Evaluate PII detection configurations.
5. Evaluate Tamarillo classification.
6. Benchmark sequential and concurrent model execution.
7. Implement mock provider infrastructure.
8. Execute full gateway load tests.
9. Validate routing, fallback and resource management.
10. Validate offline Docker deployment.
11. Analyze measured results.
12. Produce the consolidated validation report.

Complete actual experiments rather than merely creating benchmark scripts.

If an experiment cannot be executed due to hardware, dataset availability or environmental limitations, explicitly mark it as not executed and document the blocker.

The purpose of this phase is to establish reliable, reproducible evidence of Aegis's privacy detection capabilities, software correctness, concurrency benefits and resource efficiency without requiring external generative LLMs.