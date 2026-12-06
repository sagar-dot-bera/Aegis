# Software Requirements Specification (SRS)
## Aegis — Privacy-Aware AI Inference Gateway

| Document information | Details |
|---|---|
| Project | Aegis |
| Version | 1.0 |
| Status | Initial Draft |
| Architecture | Modular Monolith, Hexagonal Architecture |
| Deployment | Self-hosted |
| Target audience | AI developers and organizations |

---

# 1. Introduction

## 1.1 Purpose

Aegis is a lightweight, self-hosted AI inference gateway designed to reduce inference costs, protect sensitive user information and intelligently route requests across multiple AI models while maintaining response quality.

The system provides a unified inference endpoint through which developers can access multiple AI providers without independently implementing privacy enforcement and model routing infrastructure.

## 1.2 Project Objectives

- Reduce unnecessary AI inference expenditure.
- Protect sensitive information before external inference.
- Select appropriate AI models based on task complexity.
- Maintain low computational and memory overhead.
- Provide a simple integration and deployment experience.
- Support extensibility without major architectural changes.

## 1.3 Target Users

- AI application developers.
- AI-powered SaaS platforms.
- Organizations integrating external AI providers.
- Developers requiring control over AI inference and data privacy.

Aegis is developer infrastructure rather than a consumer-facing AI application.

## 1.4 Project Scope

Aegis will operate as an intermediary between AI applications and configured inference providers.

The system will perform sensitive data detection, privacy enforcement, request sanitization, intelligent model selection, inference execution and response reconstruction.

Aegis will not host general-purpose inference models or provide managed cloud infrastructure.

---

# 2. System Overview

## 2.1 Operational Workflow

1. An application submits an inference request to Aegis.
2. The gateway authenticates and validates the request.
3. The privacy engine detects sensitive information.
4. The policy engine determines applicable privacy restrictions.
5. Sensitive information is sanitized where permitted.
6. The routing engine selects an eligible inference model.
7. The execution engine forwards the approved request.
8. The response is reconstructed where necessary.
9. Usage metrics and privacy-safe audit records are recorded.
10. The response is returned to the application.

## 2.2 Design Principles

- Privacy as a mandatory constraint.
- Lightweight by default.
- Self-hosted infrastructure.
- Replaceable AI models and third-party dependencies.
- Minimal integration effort.
- Secure failure handling.
- Separation of business logic from infrastructure.

---

# 3. Functional Requirements

## 3.1 Inference Gateway

| ID | Requirement | Priority |
|---|---|---|
| FR-001 | Provide an OpenAI-compatible inference API. | Must |
| FR-002 | Support asynchronous inference requests. | Must |
| FR-003 | Support streaming and non-streaming responses. | Must |
| FR-004 | Authenticate client applications using API keys. | Must |
| FR-005 | Validate incoming request structures. | Must |
| FR-006 | Support configurable rate limits. | Should |
| FR-007 | Support configurable request timeouts. | Must |
| FR-052 | Provide a documented provider-neutral inference API and canonical request, response, streaming and error contracts. | Must |
| FR-053 | Translate supported inbound API formats into the canonical contract before privacy evaluation. | Must |
| FR-054 | Validate provider and model capabilities and reject unsupported request features without silently dropping them. | Must |

## 3.2 Sensitive Information Detection

The system shall employ a hybrid detection pipeline combining deterministic algorithms and a lightweight pretrained NER model.

| ID | Requirement | Priority |
|---|---|---|
| FR-008 | Detect structured sensitive information using pattern matching. | Must |
| FR-009 | Validate structured identifiers using applicable validation algorithms. | Must |
| FR-010 | Detect unstructured sensitive entities using a local ONNX NER model. | Must |
| FR-011 | Support developer-defined confidential terms and dictionaries. | Must |
| FR-012 | Combine and deduplicate overlapping detection results. | Must |
| FR-013 | Support configurable detection confidence thresholds. | Must |
| FR-014 | Allow replacement of the default NER model through a standardized interface. | Must |

### Supported Information Categories

- Names and personal identifiers.
- Email addresses.
- Phone numbers.
- Physical addresses.
- Financial identifiers.
- API keys and access tokens.
- Passwords and credentials.
- Developer-defined confidential information.

Supported categories will depend on the selected recognizers and NER model capabilities.

## 3.3 Privacy Policy Engine

| ID | Requirement | Priority |
|---|---|---|
| FR-015 | Support configurable privacy policies. | Must |
| FR-016 | Determine permitted inference destinations. | Must |
| FR-017 | Support redaction of sensitive information. | Must |
| FR-018 | Support reversible placeholder substitution. | Must |
| FR-019 | Restrict confidential requests to approved private models. | Must |
| FR-020 | Block requests that violate privacy policies. | Must |
| FR-021 | Evaluate the complete supported inference payload before external transmission. | Must |
| FR-022 | Reject unsupported payload types when their privacy cannot be evaluated. | Must |

### Privacy Actions

| Action | Description |
|---|---|
| ALLOW | Permit the request to approved providers. |
| REDACT | Remove sensitive information permanently. |
| TOKENIZE | Replace sensitive entities with reversible placeholders. |
| LOCAL_ONLY | Restrict inference to approved private endpoints. |
| BLOCK | Reject the inference request. |

When multiple policies apply, the system shall enforce the most restrictive applicable destination constraint and compatible sanitization actions.

## 3.4 Secure Entity Vault

| ID | Requirement | Priority |
|---|---|---|
| FR-023 | Maintain mappings between placeholders and original values. | Must |
| FR-024 | Isolate mappings across applications, users and sessions. | Must |
| FR-025 | Support automatic mapping expiration. | Must |
| FR-026 | Restore valid placeholders in inference responses. | Must |
| FR-027 | Support placeholder reconstruction across streaming chunk boundaries. | Must |
| FR-028 | Encrypt persistent sensitive mappings if persistence is enabled. | Must |

Sensitive mappings shall remain in memory by default.

## 3.5 Intelligent Model Routing

The routing engine shall integrate NVIDIA NeMo Switchyard with a lightweight ONNX-based task classifier.

| ID | Requirement | Priority |
|---|---|---|
| FR-029 | Classify incoming tasks according to routing requirements. | Must |
| FR-030 | Select models based on task complexity and configured capabilities. | Must |
| FR-031 | Consider configured inference costs during selection. | Must |
| FR-032 | Restrict routing to privacy-approved models. | Must |
| FR-033 | Support configurable routing strategies. | Must |
| FR-034 | Allow replacement of the default classifier model. | Must |
| FR-035 | Support privacy-compliant fallback models. | Must |
| FR-036 | Support deterministic fallback routing when classification fails. | Must |
| FR-037 | Record the reason for each routing decision without exposing sensitive data. | Should |

Privacy restrictions shall take precedence over cost and performance optimization.

## 3.6 Provider Management

| ID | Requirement | Priority |
|---|---|---|
| FR-038 | Support multiple inference providers. | Must |
| FR-039 | Support developer-provided API credentials. | Must |
| FR-040 | Support registered private inference endpoints. | Must |
| FR-041 | Maintain configurable model capability and pricing metadata. | Must |
| FR-042 | Support provider-specific request and response adapters. | Must |
| FR-043 | Implement configurable retries and circuit breakers. | Should |
| FR-044 | Prevent fallback to unauthorized inference providers. | Must |
| FR-055 | Translate canonical requests and responses through replaceable provider-specific adapters. | Must |

## 3.7 Monitoring and Evaluation

| ID | Requirement | Priority |
|---|---|---|
| FR-045 | Track input and output token usage where reported. | Must |
| FR-046 | Estimate inference expenditure using configured pricing. | Must |
| FR-047 | Record request and routing latency. | Must |
| FR-048 | Maintain privacy-safe audit records. | Must |
| FR-049 | Provide health and readiness endpoints. | Must |
| FR-050 | Provide aggregate inference usage statistics. | Should |
| FR-051 | Support offline privacy and model routing evaluation. | Must |

---

# 4. AI Model Requirements

## 4.1 Default AI Models

Aegis shall ship with two primary lightweight pretrained models.

| Model | Responsibility | Execution |
|---|---|---|
| ONNX Classification Model | Task classification for intelligent routing | Local CPU |
| Horizon PII Redactor Small (ONNX) | Sensitive entity detection | Local CPU |

Horizon PII Redactor Small is the selected default NER model, subject to integration and evaluation. Its exact revision and ONNX artifact shall be pinned after compatibility, accuracy and performance testing. The classifier checkpoint remains to be selected.

## 4.2 Routing Classifier

The classifier shall:

- Classify tasks according to defined routing categories.
- Support lightweight CPU inference.
- Return normalized classification results.
- Provide confidence scores where supported.
- Operate without mandatory external API communication.
- Support replacement with a compatible model or inference endpoint.

## 4.3 Privacy Detection Model

The NER model shall:

- Detect supported sensitive entity categories.
- Return entity types and text boundaries.
- Use surrounding linguistic context for entity recognition.
- Support efficient local execution.
- Allow replacement with alternative compatible models.

The NER model shall complement deterministic detection mechanisms rather than replace them.

## 4.4 Model Extensibility

Both model types shall be accessed through standardized interfaces.

Developers shall be able to configure alternative models without modifying the gateway's core business logic.

Replacement models and endpoints must comply with applicable privacy policies.

## 4.5 Model Limitations

Automatic detection cannot guarantee identification of every sensitive or confidential detail.

Semantic confidentiality beyond recognized entities shall primarily be controlled through explicit privacy policies, application-provided sensitivity labels and custom detection rules in V1.

---

# 5. System Architecture

## 5.1 Architectural Style

Aegis shall use a modular monolith following hexagonal architecture.

The initial release shall operate as a unified gateway application without mandatory independently deployed internal microservices.

Modules shall maintain clear interfaces to support future extraction into isolated processes when justified by performance, security or scaling requirements.

## 5.2 Hexagonal Architecture

### Domain Layer

Contains technology-independent business logic:

- Privacy policies.
- Routing constraints.
- Sensitive entity definitions.
- Model capabilities.
- Inference request and response entities.

### Application Layer

Contains application workflows and ports:

- Inference orchestration.
- Detection coordination.
- Policy evaluation.
- Model selection.
- Response reconstruction.
- Usage accounting.

### Adapter Layer

Contains third-party integrations:

- FastAPI.
- Presidio.
- ONNX Runtime.
- NVIDIA NeMo Switchyard.
- Inference providers.
- SQLite.
- Observability frameworks.

Dependencies shall point toward the application and domain layers. Core business logic shall not directly depend on third-party implementations.

The canonical inference contract is provider-neutral. Inbound API adapters translate supported client formats into that contract, and outbound provider adapters translate authorized canonical requests into provider-specific formats. The OpenAI-compatible API is an inbound compatibility adapter, not the core domain contract. Privacy evaluation applies to all supported inputs and any permitted provider-specific extensions before transmission. An extension or field that cannot be evaluated or faithfully translated shall be rejected.

## 5.3 System Modules

| Module | Responsibility |
|---|---|
| Gateway | API endpoints and request validation |
| Privacy | Detection and privacy enforcement |
| Sanitization | Redaction and placeholder substitution |
| Vault | Secure entity mapping |
| Routing | Model classification and selection |
| Inference | Provider execution and streaming |
| Registry | Provider and model configuration |
| Telemetry | Metrics and audit records |
| Evaluation | Offline benchmarking |

## 5.4 Architectural Patterns

- Hexagonal architecture.
- Modular monolith.
- Pipes and filters.
- Adapter pattern.
- Strategy pattern.
- Dependency injection.
- Circuit breaker.
- Logical control plane and data plane separation.

---

# 6. Technology Stack

## 6.1 AI and Machine Learning

| Technology | Purpose |
|---|---|
| NVIDIA NeMo Switchyard | Model routing framework |
| Microsoft Presidio | Sensitive information detection framework |
| ONNX Runtime | Lightweight local model inference |
| ONNX NER model | Context-aware entity detection |
| ONNX classifier | Task classification |
| NVIDIA NeMo Evaluator | Optional offline model evaluation |

## 6.2 Backend and Infrastructure

| Technology | Purpose |
|---|---|
| Python | Primary application language |
| FastAPI | API gateway |
| HTTPX | Asynchronous provider communication |
| asyncio | Concurrent request processing |
| Pydantic | Validation and configuration |
| SQLite | Configuration and usage storage |
| Cryptography | Encryption |
| OpenTelemetry | Observability |
| Docker | Containerized deployment |

## 6.3 Testing

| Technology | Purpose |
|---|---|
| Pytest | Unit and integration testing |
| Hypothesis | Property-based testing |
| Locust | Performance and load testing |

The Switchyard integration mechanism shall be validated before finalizing implementation. A compatible native adapter or minimal bridge may be required.

---

# 7. Non-Functional Requirements

## 7.1 Performance

| ID | Requirement |
|---|---|
| NFR-001 | Default AI models shall support CPU-based inference. |
| NFR-002 | The gateway shall not require a dedicated GPU for its default configuration. |
| NFR-003 | AI models shall be loaded once per applicable runtime instance and reused. |
| NFR-004 | The system shall support bounded concurrency and backpressure. |
| NFR-005 | Blocking ML operations shall not block the asynchronous gateway event loop. |
| NFR-006 | The system shall avoid loading unnecessary models and dependencies. |

## 7.2 Security and Privacy

| ID | Requirement |
|---|---|
| NFR-007 | Privacy detection shall execute within the self-hosted environment by default. |
| NFR-008 | Privacy enforcement failures shall fail closed. |
| NFR-009 | Original sensitive values shall not appear in telemetry or audit logs. |
| NFR-010 | Provider credentials shall be stored and accessed securely. |
| NFR-011 | External requests shall pass final privacy authorization before transmission. |
| NFR-012 | Routing and fallback decisions shall not override privacy restrictions. |
| NFR-013 | Unauthorized access to entity mappings shall be prevented. |
| NFR-014 | Outbound provider communication shall use secure transport. |

## 7.3 Maintainability

- Modules shall maintain explicit responsibilities.
- Third-party dependencies shall be accessed through adapters.
- Business logic shall be independently testable.
- Models and providers shall be replaceable.
- Configuration shall remain separate from application logic.

## 7.4 Reliability

- Support controlled retries and timeouts.
- Gracefully handle provider failures.
- Prevent unauthorized fallback.
- Provide meaningful error responses.
- Maintain consistent session isolation during concurrent execution.

## 7.5 Deployability

- Support containerized self-hosted deployment.
- Provide documented configuration options.
- Automate default model setup.
- Require minimal manual dependency configuration.
- Support deployment without mandatory external gateway services.

---

# 8. External Interfaces

## 8.1 Inference API

The primary inference interface shall use a documented provider-neutral request and response format. It shall define common chat capabilities, streaming events, usage and errors independently of any provider. The gateway shall also expose an OpenAI-compatible interface for supported requests. Provider-specific capabilities may be exposed as explicitly defined extensions only when they can be validated, privacy-evaluated and faithfully translated; unsupported features shall produce a clear error. Provider neutrality does not imply automatic support for every provider or feature: each supported provider requires an adapter and declared capabilities.

Initial endpoints:

| Method | Endpoint | Purpose |
|---|---|---|
| POST | /v1/inference | Execute a provider-neutral inference request |
| POST | /v1/chat/completions | Execute inference requests |
| GET | /v1/models | List available model aliases |
| GET | /health | Application health |
| GET | /ready | Application readiness |
| GET | /metrics | Operational metrics |

Management and metrics endpoints shall be protected as appropriate.

## 8.2 Configuration Interface

Developers shall be able to configure:

- Inference providers and credentials.
- Registered models and capabilities.
- Model pricing.
- Privacy policies.
- Custom sensitive terms.
- Classifier and NER model selection.
- Routing strategies.
- Resource limits.
- Audit retention policies.

## 8.3 Integration Interface

Applications may integrate using the provider-neutral API or configure a compatible inference client to use the OpenAI-compatible gateway endpoint.

Existing application logic should require minimal modification for supported request formats.

---

# 9. Failure Handling

| Failure | Expected behavior |
|---|---|
| Privacy detector failure | Block the affected request |
| Policy evaluation failure | Block the affected request |
| Classifier failure | Use an authorized deterministic fallback or reject |
| Provider unavailable | Select a privacy-approved fallback |
| Private inference unavailable | Reject if cloud inference is prohibited |
| Entity vault failure | Reject affected requests |
| Unknown placeholder | Do not restore an unauthorized value |
| Resource exhaustion | Apply backpressure or reject the request |
| Telemetry failure | Continue only where configured audit policies permit |

---

# 10. Evaluation and Acceptance Criteria

## 10.1 Privacy Evaluation

- Sensitive entity detection precision, recall and F1-score.
- Sensitive data leakage rate.
- Over-redaction rate.
- Placeholder reconstruction accuracy.
- Cross-session isolation correctness.
- Downstream task quality after sanitization.

## 10.2 Routing Evaluation

- Task classification accuracy.
- Model selection effectiveness.
- Inference cost reduction.
- Response quality retention.
- Routing latency.
- Performance against static and rule-based routing baselines.

## 10.3 System Evaluation

- Idle and peak RAM consumption.
- CPU utilization.
- Request throughput.
- P50, P95 and P99 gateway overhead.
- Concurrent request handling.
- Failure recovery behavior.

## 10.4 Preliminary Engineering Targets

| Metric | Proposed Target |
|---|---|
| Idle gateway memory | Below 1 GB |
| Gateway processing overhead | P95 below 150 ms on a defined reference workload |
| Sensitive entity detection recall | At least 95% |
| Sensitive entity detection precision | At least 95% |
| Inference cost reduction | At least 30% against a defined strong-model baseline |
| Response quality retention | At least 95% of baseline score |
| Unauthorized routing | Zero violations in deterministic policy tests |
| Cross-session mapping leakage | Zero violations in isolation tests |

These are preliminary engineering targets, not achieved benchmarks. Final thresholds shall be established after model selection and initial performance evaluation.

---

# 11. Deployment Requirements

Aegis shall be distributed as a self-hosted containerized application.

Developers shall provide their own inference credentials, model endpoints and deployment resources.

The default deployment shall include:

- Aegis application.
- Lightweight ONNX routing classifier.
- Lightweight ONNX NER model.
- Local configuration and storage.
- Privacy and routing engines.

No mandatory external LLM server shall be required for gateway operation.

---

# 12. Out of Scope for V1

- General-purpose LLM hosting.
- Managed cloud infrastructure.
- Mandatory local LLM servers.
- Custom model training and fine-tuning.
- Consumer-facing chatbot.
- Agent orchestration.
- Semantic caching.
- Image and audio privacy detection.
- Kubernetes orchestration.
- Enterprise identity management.
- Advanced semantic confidentiality classification.
- Independently deployed internal microservices.

---

# 13. Future Extensibility

The architecture shall leave room for:

- Advanced contextual privacy models.
- Custom trained routing classifiers.
- Additional inference providers.
- GPU-accelerated detection.
- Isolated AI workers.
- Distributed deployment.
- Alternative storage engines.
- Adaptive routing strategies.
- Application-specific privacy profiles.
- Administrative dashboards.

Future extensions shall not compromise the lightweight default deployment.

---

# 14. Open Technical Decisions

The following decisions require further investigation:

1. Selection of the default ONNX routing classifier.
2. Pinning and validation of the selected Horizon PII Redactor Small ONNX artifact, tokenizer and license attribution.
3. Compatibility between the classifier and NeMo Switchyard.
4. Routing classification categories and output contracts.
5. Supported languages and sensitive entity categories.
6. Model redistribution licenses.
7. Reference hardware and final resource budgets.
8. Provider support for the initial release.

---

# 15. Project Summary

Aegis is a lightweight, extensible and self-hosted AI inference gateway that combines intelligent model routing with privacy enforcement.

By leveraging existing AI frameworks, lightweight local models and modular software architecture, Aegis aims to provide cost-efficient and privacy-conscious inference infrastructure without imposing unnecessary computational or deployment complexity.
