# Aegis V1 Build Plan

Based on [project_srs.md](./project_srs.md), version 1.0 (initial draft).

## Starting point and outcome

The repository contains an early text gateway prototype, including streaming, authentication, local detection and classification, privacy policies, an in-memory vault, Switchyard routing and an OpenAI-compatible provider adapter. Process-local metrics, a detection scoring tool and a container definition are present. These capabilities require broader integration, deployment and security validation; durable audit, full evaluation and production release criteria remain outstanding. The SRS's preliminary performance and quality numbers are targets to validate, not established results.

## Remaining work and current priorities

1. **Streaming routing:** shared privacy-filtered selection, authorization, pre-output fallback and stream close are implemented. Add timeout and cancellation stress tests and validate provider streaming capabilities before release.
2. **Streaming HTTP:** neutral and OpenAI-compatible SSE endpoints and split-placeholder integration test are implemented. Complete disconnect, malformed-stream and representative client compatibility tests (FR-003, 027).
3. **Gateway contracts:** complete capability validation and client contract tests beyond the documented text subset and message-role filtering (FR-001, 052–055).
4. **Privacy and routing hardening:** validate model accuracy and long inputs, expand isolation and failure tests, configurable strategies and capabilities, provider coverage and resource limits (FR-014–015, 021, 030–034, 040–042).
5. **Operations:** implement privacy-safe audit, usage, cost, latency and protected metrics; decide storage, retention and audit failure policy (FR-037, 045–050).
6. **Evaluation and release:** establish datasets and baselines, measure SRS targets, package a self-hosted container and verify a clean deployment (FR-051 and deployment requirements). Rate limiting, retries and circuit breakers are Should requirements to schedule before release.

Progress is based on code inspection, not verified release acceptance. Tests and CI must be run in an environment with an accessible Python 3.13 installation. The existing feasibility decisions still need documented compatibility, license, performance and accuracy evidence.

Baseline update: 24 tests passed on the current Windows environment with local model artifacts present; lint, type and formatting checks passed. This is not a clean-install or deployment verification. The prototype API contract is documented in [api.md](./api.md); streaming and capability validation remain open.

Current increment: model routing filters on configured message roles and declared streaming capability. Both public endpoints support the documented text-only streaming subset, with guarded reconstruction and generic stream errors. Wider compatibility, disconnect and failure testing remain open. The full local suite passed 31 tests after this integration.

Operations and evaluation increment: authenticated process-local aggregate metrics and character-level detection scoring are implemented. Metrics are not durable audit records, do not estimate cost or measure routing latency, and omit streaming usage. The synthetic smoke dataset cannot establish model accuracy; representative versioned datasets and release evaluation remain required.

Latest hardening: upstream streams require a stop reason before the completion marker, malformed or oversized events are rejected, and request message counts and total content are bounded after JSON parsing. Configure an upstream reverse proxy body-size limit as well. Container build and production readiness remain unverified.

Verification: 38 local tests passed after streaming hardening, including malformed/truncated upstream events and timeout while concurrency is saturated. This does not replace real client, disconnect, load, privacy evaluation, or container deployment testing.

Audit increment: optional SQLite audit records a fixed outbound-attempt event and generated request ID before each authorized provider call; configured audit failures fail closed. It does not yet record outcomes, routing reasons, usage, costs, or implement retention, and is disabled unless configured. Production acceptance requires deciding and enforcing the audit policy and completing these gaps.

Routing increment: `switchyard` and deterministic `lowest_cost` strategies are selectable; the latter avoids loading the classifier. The price inputs remain comparison weights, so this is not a token-adjusted expenditure calculation.

Gemini increment: the Google OpenAI-compatible text adapter uses a fixed Google endpoint and has mock tests for streaming, non-streaming and privacy enforcement. Live behavior remains unverified without a Gemini API key. A Docker image build and network-isolated health/readiness smoke test passed on Docker Desktop; provider connectivity and a production deployment remain unverified.

Reliability increment: optional per-process rolling-window inference rate limiting is implemented. It is not shared across workers or replicas; distributed enforcement remains a deployment responsibility. The full local suite passed 41 tests before the rate-limit addition; gateway tests passed after it.

The project and Python package are named `aegis`, matching the product name **Aegis**.

## Decisions and feasibility gate

Complete these investigations first, document evidence and select versions before committing to the integration design:

1. Verify Python 3.13 compatibility and packaging for FastAPI, Presidio, ONNX Runtime, and the proposed Switchyard integration on the intended deployment platforms. If a dependency requires a different Python version, explicitly revise the supported runtime and project configuration.
2. Prototype the NeMo Switchyard integration and identify a supported API, deployment footprint, license, and whether a native adapter or minimal bridge is needed. Measure its overhead. Record the decision and any SRS change needed if it cannot meet the monolith or resource constraints.
3. Use [Horizon PII Redactor Small](https://huggingface.co/Horizon-Labs/pii-redactor-small) as the selected default NER model. Pin a reviewed revision and ONNX artifact, verify checksums and attribution, and benchmark tokenizer compatibility, labels, offsets, long-input coverage, accuracy, memory and latency before enabling inference. Benchmark and select the local CPU classifier separately.
4. Define V1 languages, entity categories, classifier labels, provider adapters, model capabilities and cost units. Select reference hardware and representative evaluation datasets. Explicitly record known detection limitations.
5. Specify the provider-neutral API and canonical request, response, streaming, usage and error contracts, plus the supported OpenAI-compatible subset and translation rules. Define message fields, tools, capabilities and any provider-specific extensions. Reject unsupported, unevaluable or untranslatable content before outbound transmission; never silently discard features. Define how clients identify applications, users, sessions and sensitivity labels.
6. Define policy precedence, default-deny behavior, destination trust classification, redaction/tokenization compatibility, audit availability requirements, and the security boundaries of private endpoints. Decide whether encrypted persistent vault storage is included in V1; in-memory is the default.

**Gate:** documented decisions, working dependency and Switchyard proofs of concept, selected model candidates and test data, and an agreed API/privacy contract. Resolve incompatible requirements before building around an assumption.

## Implementation phases

### 1. Foundation and contracts

- Set up dependency management, formatting, linting, type checking, pytest, CI, configuration loading, structured errors and a minimal FastAPI application. Pin and document the tested Python and dependency versions.
- Establish domain, application and adapter boundaries for gateway, privacy, sanitization, vault, routing, inference, registry, telemetry and evaluation. Define ports for detectors, policies, vault, classifiers, routers, providers and audit storage.
- Define immutable request context, entity spans, policy decisions, destination constraints, model metadata and provider-neutral request, response, stream and error contracts. Implement inbound translation ports and capability declarations; wire dependencies at the application boundary.
- Add key-based client authentication, request validation, request IDs, configurable timeouts, health and readiness endpoints. Protect management and metrics endpoints as configured. Document secret injection and avoid logging credentials or request bodies.

**Exit:** application starts and readiness reflects required dependencies; contract tests demonstrate invalid requests and authentication failures cannot reach a provider. Covers FR-004–005, FR-007, FR-049 and architectural foundations.

### 2. Privacy enforcement and vault

- Implement deterministic recognizers, applicable identifier validation, configurable confidential dictionaries and a local ONNX NER adapter. Normalize offsets, confidence and entity types; define and test overlapping-span resolution.
- Implement policy evaluation for ALLOW, REDACT, TOKENIZE, LOCAL_ONLY and BLOCK. Combine destination restrictions conservatively and define compatible sanitization precedence. Evaluate every supported text-bearing field; reject unsupported fields or content types that cannot be evaluated.
- Implement request-scoped placeholders and an in-memory vault with application/user/session isolation, expiration and cleanup. If persistence is enabled, use authenticated encryption and externally supplied keys; define key management and retention before enabling it.
- Apply final destination authorization immediately before every outbound attempt. Detector, policy or vault failures fail closed. Keep sensitive values and mappings out of logs, traces, metrics and error responses.

**Exit:** privacy tests cover full supported payloads, overlaps, policy combinations, failures, isolation, expiration and unauthorized destinations; no outbound request occurs after a privacy failure. Covers FR-008–028 and NFR-007–013.

### 3. Routing and provider execution

- Build the provider/model registry with private/public destination classification, capabilities, pricing and credentials supplied through secure configuration. Implement replaceable outbound adapters for the initial providers selected in the feasibility gate, including a private endpoint. Validate capabilities and translate canonical requests without silently dropping features.
- Integrate the chosen classifier behind a replaceable port and the validated Switchyard adapter. Filter eligible models by privacy and capability first, then apply configurable cost/complexity strategies. Use an authorized deterministic fallback on classifier failure.
- Implement asynchronous provider execution, configurable timeouts, bounded concurrency and backpressure. Run blocking local ML outside the event loop and load models once per runtime instance. Add retries/circuit breakers where feasible, avoiding duplicate or unsafe retries after a stream has begun.
- Reauthorize each fallback destination and never expand the original policy's allowed set. Return clear errors when no eligible destination is available.

**Exit:** integration tests using mock providers prove selection, cost metadata, timeout, saturation, classifier failure and privacy-compliant fallback behavior. Covers FR-029–044 and NFR-001–006, NFR-012, NFR-014.

### 4. Streaming and API compatibility

- Implement the provider-neutral `/v1/inference` endpoint and OpenAI-compatible `/v1/chat/completions` inbound adapter, plus model alias listing, against the agreed contracts. Translate both inbound formats into the same privacy-enforced workflow and normalize usage and provider errors.
- Implement provider-neutral streaming events and OpenAI-compatible streaming translation, plus incremental placeholder reconstruction that handles arbitrary chunk boundaries, partial placeholders, unknown placeholders, cancellation and end-of-stream cleanup. Keep mappings scoped to the originating request/session.
- Verify supported clients against both response modes. Define behavior for stream interruption and usage data that a provider does not report.

**Exit:** contract and integration tests exercise both modes, split placeholders at every boundary, concurrent sessions, disconnects and malformed provider streams. Covers FR-001–003, FR-026–027 and FR-045.

### 5. Observability, evaluation and deployment

- Record privacy-safe audit events, routing reasons, latency, reported token usage and estimated cost; expose protected metrics. Implement configured audit retention and explicitly handle audit-storage failure according to policy. Store configuration and aggregate usage in SQLite as appropriate.
- Build repeatable offline evaluation for detection, reconstruction and routing, comparing against static and rule-based baselines. Measure precision, recall, leakage, over-redaction, quality retention and cost using versioned datasets and documented scoring.
- Package the service, default model setup and configuration in a self-hosted container. Document startup, credentials, policies, provider registration, supported API fields, security assumptions, model licenses, upgrades and troubleshooting. Ensure no mandatory external gateway or local LLM server is required.
- Run load and failure tests on reference hardware; record idle/peak memory, CPU, throughput and gateway overhead percentiles separately from provider latency. Tune resource limits only after measuring.

**Exit:** a clean deployment can run the documented supported flow; evaluation reports and operational documentation are reproducible. Covers FR-045–051 and deployment requirements.

## Cross-cutting verification and release gates

- **Privacy:** test every supported input field and every outbound path, including fallbacks. Inject detector, policy, vault and audit failures; verify fail-closed behavior where required. Seed sensitive values and assert they do not appear in captured logs, traces, metrics or errors.
- **Isolation:** exercise concurrent applications, users and sessions; verify mappings cannot cross boundaries or survive their intended lifetime. Test unknown and adversarial placeholders and stream fragmentation.
- **Compatibility:** run contract tests for the neutral API, representative OpenAI clients and each supported provider. Verify equivalent supported requests enter the same privacy workflow and unsupported capabilities, extensions, multimodal and other unevaluable payloads are rejected before network access.
- **Reliability:** test cancellation, timeouts, exhausted concurrency, provider failure, private-only failure, retry limits and recovery. Confirm readiness accurately reports unavailable mandatory components.
- **Evaluation:** publish dataset composition, reference hardware, provider/model versions, workloads and scoring methodology with results. Measure against the SRS preliminary targets: under 1 GB idle memory, P95 gateway overhead under 150 ms, 95% detection precision and recall, 30% cost reduction, and 95% quality retention. These are not release claims until measured and approved; zero unauthorized routing and cross-session leakage are required in deterministic tests.
- **Release:** require passing CI and security/privacy tests, documented limitations and configuration, reproducible model acquisition, license review, and a deployment smoke test. Record any unmet target or deferred Should requirement explicitly before release.

## Requirement tracking

| SRS scope | Planned implementation |
|---|---|
| FR-001–007, FR-052–054: gateway and neutral contract | Phases 1, 4; configurable rate limiting is a Should item to schedule before release if feasible |
| FR-008–028: detection, policy, vault | Phase 2; streaming restoration completed in phase 4 |
| FR-029–044, FR-055: routing and provider adapters | Phase 3; routing-decision audit in phase 5; retries and circuit breakers are Should items |
| FR-045–051: monitoring and evaluation | Phase 5; aggregate statistics are a Should item |
| NFR-001–014 and deployment | Phases 1–5 and cross-cutting release gates |

## Recommended execution order

Continue with gateway contract gaps and streaming, then harden privacy and routing, add operations, and complete evaluation and deployment. Close the remaining feasibility evidence alongside these phases. No phase is complete until its exit criteria and cross-cutting checks pass.
