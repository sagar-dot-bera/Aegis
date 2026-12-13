# Aegis — Phase 3: Universal Inference Protocol and Provider-Agnostic Architecture

## 1. Project context

Aegis is a lightweight, self-hosted, privacy-aware AI inference gateway designed to protect sensitive information, intelligently route inference requests and reduce inference expenditure while maintaining response quality.

The existing architecture uses:

- Python and FastAPI.
- Modular monolith and hexagonal architecture.
- Horizon PII Redactor Small.
- Microsoft Presidio.
- Tamarillo Prompt Complexity Router Tiny EN.
- NVIDIA NeMo Switchyard.
- CPU-only ONNX Runtime.
- OpenAI-compatible provider adapters.
- Gemini provider adapter.
- Request-scoped entity vault.
- Streaming response reconstruction.
- Configurable privacy policies.
- SQLite audit logging.
- TOML-based configuration.

Phase 1 and Phase 1.5 addressed offline validation, privacy accuracy, concurrency, performance and reliability.

Phase 2 addresses live inference, downstream model evaluation, privacy impact on response quality and estimated cost savings.

Phase 3 must introduce a universal, provider-independent inference architecture that allows applications using different SDKs to communicate with Aegis and access any compatible, privacy-authorized inference provider.

Do not assume Phase 2 has successfully achieved every objective. Inspect its final implementation and validation report before starting.

## 2. Primary objective

Aegis must become independent of both:

1. The incoming client API protocol.
2. The outgoing inference provider protocol.

A developer using the OpenAI, Anthropic or Google GenAI SDK should be able to communicate with Aegis using supported native request formats.

Aegis must normalize incoming requests into a universal internal representation, apply privacy processing, determine compatible destinations, intelligently route the request and translate it into the selected provider's API format.

The response must be translated back into the original client's expected format.

For example, the following combinations should become possible for supported features:

| Incoming SDK | Outgoing provider |
|---|---|
| OpenAI | Gemini |
| OpenAI | Groq |
| Anthropic | Gemini |
| Anthropic | OpenAI |
| Google GenAI | OpenAI |
| Google GenAI | Anthropic |
| Google GenAI | Self-hosted model |

These combinations are architectural objectives. Actual execution requires appropriate adapters, configured providers and compatible capabilities.

The client's SDK must not automatically determine which provider executes the request.

## 3. Review the existing implementation

Inspect the latest repository, including:

- `README.md`
- `doc/project_srs.md`
- `doc/AEGIS_IMPROVEMENT_PLAN.md`
- `doc/OFFLINE_VALIDATION_REPORT.md`
- `doc/PHASE_1_5_VALIDATION_REPORT.md`
- `doc/PHASE_2_VALIDATION_REPORT.md`
- `doc/api.md`
- `doc/operations.md`
- `src/aegis/domain/contracts.py`
- `src/aegis/application/ports.py`
- `src/aegis/application/privacy.py`
- `src/aegis/application/routing.py`
- `src/aegis/application/guarded_execution.py`
- `src/aegis/application/stream_reconstruction.py`
- `src/aegis/adapters/http.py`
- `src/aegis/adapters/openai_provider.py`
- `src/aegis/adapters/gemini_provider.py`
- `tests/`
- `benchmarks/`

Adapt these paths to the latest repository structure.

Record the starting Git commit.

Identify existing abstractions that can be extended rather than replaced.

Preserve Phase 2 functionality, benchmark results, configuration compatibility and existing tests.

Do not overwrite or interfere with unfinished Phase 2 experiments.

## 4. Target architecture

Implement a hub-and-spoke protocol translation architecture.

```text
               CLIENT APPLICATIONS

   OpenAI SDK    Anthropic SDK    Google GenAI SDK
       |               |                 |
       v               v                 v
   OpenAI          Anthropic          Gemini
   Inbound         Inbound            Inbound
       |               |                 |
       +---------------+-----------------+
                       |
                       v
          AEGIS INTERMEDIATE REPRESENTATION
                       |
                       v
                  AEGIS CORE

          Request validation
          Privacy detection
          Policy enforcement
          Request sanitization
          Capability filtering
          Complexity classification
          Intelligent routing
          Destination authorization
                       |
                       v
              OUTBOUND ADAPTER LAYER
                       |
       +---------------+-----------------+
       |               |                 |
       v               v                 v
   OpenAI          Anthropic          Native
   Compatible      Adapter            Gemini
   Adapter                            Adapter
       |               |                 |
       v               v                 v
    Providers        Claude            Gemini
```

The response follows the reverse path:

```text
Provider Response
       |
Outbound Response Normalization
       |
Canonical Response / Stream Events
       |
Privacy-Safe Response Reconstruction
       |
Inbound Response Serialization
       |
Original Client SDK
```

Do not implement direct point-to-point translators between every protocol combination.

For N inbound protocols and M outbound protocols, the architecture should require approximately N + M protocol adapters rather than N × M independent translators.

End-to-end compatibility testing must still cover supported cross-protocol combinations.

## 5. Phase 3.1 — Aegis Intermediate Representation

Introduce a versioned, provider-independent internal representation called the Aegis Intermediate Representation, or AIR.

Use existing domain contracts as the starting point.

OpenAI's API can serve as inspiration because of its widespread adoption, but AIR must not be permanently restricted to OpenAI's API schema.

Do not import provider SDK types into the domain or application layers.

### Core AIR components

Implement or extend the following abstractions:

| Component | Responsibility |
|---|---|
| `InferenceRequest` | Canonical inference request |
| `Message` | Canonical conversational message |
| `ContentBlock` | Typed message content |
| `GenerationConfig` | Common generation parameters |
| `RequiredCapabilities` | Required model and protocol features |
| `ProviderExtensions` | Typed provider-specific options |
| `InferenceResponse` | Canonical buffered response |
| `StreamEvent` | Canonical streaming event |
| `Usage` | Normalized token consumption |
| `FinishReason` | Normalized completion reason |
| `InferenceError` | Canonical failure information |
| `ProviderCapabilities` | Provider and model capabilities |

### Illustrative request structure

```python
@dataclass(frozen=True)
class InferenceRequest:
    model: str
    messages: tuple[Message, ...]
    generation: GenerationConfig
    stream: bool
    required_capabilities: frozenset[Capability]
    extensions: ProviderExtensions
```

This is an architectural example. Adapt it to the existing domain implementation.

### Common generation parameters

Initially support:

- Maximum output tokens.
- Temperature.
- Top-p sampling.
- Stop sequences.
- Streaming.
- Supported response formats.

Represent optional fields carefully.

Distinguish between:

- A field omitted by the client.
- A field explicitly set to a value.
- A field explicitly set to null, where the source protocol permits it.
- A default applied by Aegis or the provider.

Do not introduce behavioural changes by applying undocumented defaults during translation.

### Content representation

Design AIR around typed content blocks rather than assuming every message permanently consists of a single string.

Initially implement text content.

Design extension points for:

- Images.
- Documents.
- Audio.
- Tool definitions.
- Tool calls.
- Tool results.
- Reasoning content.
- Structured responses.

Do not accept unsupported content types merely because AIR can represent them.

Unsupported content must be rejected until privacy inspection, routing and serialization support are implemented.

### Requirements

AIR must be:

- Provider-independent.
- Strongly typed.
- Validated.
- Versioned.
- Extensible.
- Suitable for buffered and streaming inference.
- Compatible with mandatory privacy enforcement.
- Deterministically serializable where required for request integrity.

Preserve existing prepared-request integrity guarantees when extending the canonical schema.

Add tests proving that changing privacy-relevant fields after preparation invalidates authorization.

## 6. Phase 3.2 — Universal inbound protocol normalization

Implement a shared inbound normalization layer.

The layer must accept supported provider-native HTTP requests and convert them into AIR.

It must not execute inference directly.

### Required inbound protocols

Implement:

1. OpenAI Chat Completions.
2. Anthropic Messages.
3. Google Gemini GenerateContent.
4. Existing Aegis canonical API.

Retain existing endpoints and behaviour where practical.

OpenAI Responses API compatibility may be introduced as a separate adapter if required, but full support is not a mandatory Phase 3 deliverable.

### Endpoint targets

Support the relevant text-inference subsets of endpoints such as:

```text
POST /v1/chat/completions
POST /v1/messages
POST /v1beta/models/{model}:generateContent
POST /v1beta/models/{model}:streamGenerateContent
POST /v1/inference
```

Verify exact endpoint formats and request semantics against current official provider documentation and pinned SDK versions.

Do not assume that every provider follows identical URL structures or authentication conventions.

### Inbound adapter responsibilities

Each adapter must handle:

- Protocol-specific request validation.
- Authentication extraction.
- Endpoint-specific model identifiers.
- Message normalization.
- Role translation.
- System instruction normalization.
- Generation configuration normalization.
- Required capability extraction.
- Provider-specific extension validation.
- Response serialization.
- Streaming event serialization.
- Protocol-specific error serialization.

Determine the protocol through registered endpoints and explicit protocol context.

Do not rely on ambiguous JSON heuristics to identify an incoming API.

### Shared application boundary

Every inbound adapter must invoke the same application-level inference service.

Do not duplicate:

- Privacy detection.
- Privacy policies.
- Model routing.
- Request admission.
- Rate limiting.
- Destination authorization.
- Auditing.
- Placeholder reconstruction.
- Usage accounting.

All supported client SDKs must pass through the same security-critical workflow.

## 7. Phase 3.3 — Hybrid declarative protocol translation engine

Implement a hybrid translation system that combines configuration-driven field mappings with registered Python transformation handlers.

The purpose is to reduce repeated adapter code and make adding new protocols easier.

### Declarative mapping example

```toml
[protocol]
name = "gemini"
version = "v1beta"

[request_mapping]
temperature = "generationConfig.temperature"
max_output_tokens = "generationConfig.maxOutputTokens"
top_p = "generationConfig.topP"

[message_mapping]
messages = "contents"
role = "role"
content = "parts"

[role_mapping]
user = "user"
model = "assistant"
```

This is illustrative rather than a required final configuration schema.

### Generic mapping engine

Support:

- Nested field extraction.
- Field renaming.
- Path traversal.
- List transformations.
- Role mappings.
- Enum mappings.
- Required-field validation.
- Optional-field handling.
- Explicit default values.
- Type validation.
- Registered transformation handlers.

### Custom transformation handlers

Use Python handlers for transformations that cannot safely be represented by simple field mappings.

Examples include:

- Combining system instruction structures.
- Converting provider-specific content blocks.
- Preserving ordered message parts.
- Translating stop conditions.
- Normalizing structured outputs.
- Translating provider-specific extensions.
- Streaming state machines.
- Usage normalization.
- Error translation.

### Security requirements

Protocol configuration is privileged deployment configuration.

Do not allow ordinary inference clients to supply executable mapping definitions.

Never use:

- `eval()`.
- Arbitrary Python execution.
- Dynamic code execution from TOML.
- Unrestricted expression languages.
- Unvalidated dynamic imports.

Use a fixed, allowlisted registry of transformation handlers.

Validate all mapping definitions at startup.

Reject invalid configurations, ambiguous mappings and mappings that could silently discard required information.

Do not attempt to build a general-purpose programming language inside TOML.

Prefer explicit Python code when a declarative transformation becomes difficult to audit.

The final system should be hybrid rather than forcing every protocol behaviour into configuration.

## 8. Phase 3.4 — Solve the lossy translation problem

The universal representation must preserve supported request semantics.

Provider-specific information must not silently disappear during normalization.

Examples include:

- Anthropic cache-control directives.
- OpenAI reasoning-effort parameters.
- Gemini thinking configuration.
- Gemini safety configuration.
- Provider-specific structured output settings.
- Provider-specific token-budget semantics.

Verify current feature names and availability before implementation.

### Provider extensions

Introduce typed, namespaced extensions.

Illustrative structure:

```json
{
  "model": "auto",
  "messages": [
    {
      "role": "user",
      "content": "Explain gravity"
    }
  ],
  "extensions": {
    "anthropic": {
      "cache_control": {
        "type": "ephemeral"
      }
    }
  }
}
```

Do not implement unrestricted pass-through dictionaries.

Each supported extension must define:

- Namespace.
- Schema.
- Validation rules.
- Semantic meaning.
- Privacy inspection requirements.
- Required provider capabilities.
- Supported outbound transformations.
- Supported inbound response representation, where relevant.

Provider-specific metadata attached to content blocks must retain its original scope and association.

For example, do not flatten a content-block-level cache directive into an unrelated global setting.

### Translation outcomes

Every explicitly requested feature must produce one of the following outcomes:

1. Losslessly translated.
2. Translated through a documented semantic equivalent.
3. Preserved as a validated provider-specific extension.
4. Rejected as unsupported.

Do not silently approximate features whose semantics materially differ.

### Translation policies

Implement strict translation as the default.

An optional best-effort policy may be designed for explicitly nonessential features, but must require developer opt-in and surface any omitted or approximated functionality.

Best-effort mode must never weaken:

- Privacy rules.
- Safety restrictions.
- Destination authorization.
- Required output contracts.
- Explicitly mandatory generation constraints.

Unknown extensions must be rejected.

## 9. Phase 3.5 — Capability-aware model registry

Extend the existing model registry to represent provider and model capabilities.

Provider compatibility must not be determined solely by model tier or provider name.

### Capability representation

Support capabilities such as:

- Text generation.
- Buffered inference.
- Streaming.
- System instructions.
- Temperature.
- Top-p.
- Stop sequences.
- Maximum output tokens.
- Structured JSON responses.
- Provider-specific reasoning controls.
- Provider-specific safety controls.
- Provider-specific caching directives.
- Token usage reporting.

Design additional capabilities for tools and multimodal content, but do not advertise them as supported until implemented and tested.

### Separate capability dimensions

Distinguish:

1. What the incoming protocol can represent.
2. What AIR can represent.
3. What the outbound adapter can serialize.
4. What the selected provider and model actually support.
5. What the original client protocol can represent in the resulting response.

A feature is usable only when the complete translation and execution path supports it.

### Configuration example

```toml
[[providers]]
kind = "openai_compatible"
alias = "provider-efficient"
destination = "provider-a"
base_url = "https://provider.example/v1"
provider_model = "CONFIGURED_MODEL"
api_key_env = "PROVIDER_API_KEY"
tier = "efficient"

[providers.capabilities]
text = true
streaming = true
system_messages = true
temperature = true
structured_output = false

[providers.limits]
context_window = 128000
max_output_tokens = 4096

[providers.pricing]
input_cost_per_million = 0.10
output_cost_per_million = 0.40
```

All model identifiers, prices and limits above are illustrative.

Preserve backward compatibility with existing provider configuration fields or provide a documented migration.

Validate capability declarations against the adapter's implemented functionality.

A configuration file must not enable functionality that the adapter cannot actually support.

## 10. Phase 3.6 — Capability-aware intelligent routing

Integrate AIR capabilities into the existing privacy-aware routing engine.

Preserve Tamarillo and Switchyard unless Phase 2 has already introduced a justified alternative.

Do not train a new routing model during this architectural phase.

### Routing workflow

The intended workflow is:

```text
All configured models
        |
Requested alias restrictions
        |
Privacy-authorized destinations
        |
Required capability filtering
        |
Context and generation constraints
        |
Provider availability and circuit state
        |
Complexity and quality-aware ranking
        |
Cost-aware model selection
        |
Final outbound authorization
```

Adapt the ordering to preserve existing concurrency optimizations and privacy invariants.

Local complexity analysis and privacy preparation may continue concurrently.

No external provider request may occur before privacy processing and final authorization complete.

### Required behaviour

If a client requests a Gemini-specific feature:

- Preserve the feature during normalization.
- Determine the required capability.
- Exclude incompatible models.
- Route only to compatible, privacy-authorized models.

If no such model exists, return a clear protocol-compatible error.

Do not silently remove the feature to access a cheaper model.

If only one compatible candidate remains, avoid unnecessary complexity classification where possible.

All retries and fallback attempts must remain within the same approved capability and privacy constraints.

The routing engine must remain independent of the inbound SDK.

## 11. Phase 3.7 — Outbound provider architecture

Retain and improve the existing generic OpenAI-compatible outbound adapter.

This adapter should support compatible providers through TOML configuration without requiring new Python code.

Potential providers include OpenAI-compatible hosted inference APIs and self-hosted inference servers.

Do not assume every compatible provider supports the same parameters, streaming behaviour or response format.

### Required outbound adapters

Implement or retain:

- Generic OpenAI-compatible adapter.
- Existing Gemini adapter.
- Native Anthropic adapter.

Introduce native Gemini outbound translation where necessary to support Gemini-specific functionality unavailable through its OpenAI-compatible interface.

Do not rewrite the existing Gemini adapter unnecessarily.

### Adapter responsibilities

Every outbound adapter must handle:

- AIR request serialization.
- Provider authentication.
- Endpoint construction.
- Generation parameter translation.
- Validated extension serialization.
- Capability validation.
- Buffered response normalization.
- Streaming event normalization.
- Token usage normalization.
- Completion reason normalization.
- Provider error translation.

The application layer must interact with a common provider interface.

### Configuration-driven provider factory

Create or extend a provider adapter registry.

Illustrative interface:

```python
class ProviderAdapter(Protocol):
    async def infer(
        self,
        request: InferenceRequest,
    ) -> InferenceResponse: ...

    def stream(
        self,
        request: InferenceRequest,
    ) -> AsyncIterator[StreamEvent]: ...
```

Adapter factories must be registered explicitly.

Providers using an existing compatible adapter should be addable through configuration alone.

Adding a genuinely new API protocol may require new mapping definitions and custom handlers.

Do not introduce LiteLLM as a mandatory dependency.

If an optional unified-provider adapter is considered, it must preserve Aegis's authorization, auditing, retry and outbound privacy boundaries.

## 12. Phase 3.8 — Universal streaming event architecture

Extend the existing canonical streaming abstraction.

Do not directly translate arbitrary provider SSE chunks into another provider's SSE format.

Normalize outbound provider streams into typed canonical events, process them through Aegis and serialize them into the originating client's expected protocol.

### Canonical event types

Design support for events such as:

```python
class StreamEventType(Enum):
    MESSAGE_START = "message_start"
    CONTENT_BLOCK_START = "content_block_start"
    CONTENT_DELTA = "content_delta"
    CONTENT_BLOCK_END = "content_block_end"
    REASONING_DELTA = "reasoning_delta"
    TOOL_CALL_START = "tool_call_start"
    TOOL_CALL_DELTA = "tool_call_delta"
    TOOL_CALL_END = "tool_call_end"
    USAGE_UPDATE = "usage_update"
    MESSAGE_END = "message_end"
    ERROR = "error"
```

This is an illustrative event model.

Only enable event types whose full processing and serialization paths are implemented.

### Event metadata

Preserve:

- Message identifiers.
- Content-block identifiers.
- Block ordering.
- Sequence information.
- Delta content.
- Usage information.
- Completion reasons.
- Error information.
- Relevant provider-specific metadata.

Use typed event payloads rather than a single unrestricted dictionary.

### Streaming state machine

Implement state validation for:

- Stream initialization.
- Message start.
- Content-block start.
- Content delta.
- Content-block completion.
- Usage updates.
- Message completion.
- Error termination.
- Unexpected end of stream.
- Client cancellation.

Handle valid protocol differences in event ordering without incorrectly assuming every provider emits identical sequences.

Normalize providers that emit cumulative usage differently from providers that emit usage increments.

Prevent token usage from being counted multiple times.

### Placeholder reconstruction

Preserve Aegis's existing streaming reconstruction guarantees.

Test:

- Placeholders split across chunks.
- Placeholders split across transport fragments.
- Multiple placeholders in one event.
- Repeated placeholders.
- Unknown placeholders.
- Cross-request isolation.
- Stream cancellation.
- Incomplete placeholders.
- Unexpected stream termination.
- Reconstruction within content-block boundaries.

Do not reconstruct arbitrary identifiers or opaque provider metadata as if they were user-visible text.

### Resource management

Maintain:

- Bounded buffering.
- Backpressure.
- Cancellation propagation.
- Request timeouts.
- Maximum event sizes.
- Maximum stream duration where configured.
- Proper provider connection cleanup.

Do not buffer the complete response merely to simplify streaming translation.

Do not retry or switch providers after the response has become externally committed in a way that prevents safe retry.

Preserve the existing no-fallback-after-partial-output guarantee.

## 13. Phase 3.9 — Canonical response and error translation

Normalize buffered provider responses into AIR.

Support:

- Generated content.
- Model identity.
- Message identifiers.
- Token usage.
- Completion reasons.
- Supported response metadata.
- Canonical errors.

Distinguish between:

- Requested model alias.
- Selected provider model.
- Client-visible model identifier.
- Provider-reported model identifier.

Define documented rules for model identity translation.

### Completion reasons

Create normalized representations for conditions such as:

- Normal completion.
- Output length limit.
- Stop sequence.
- Safety-related termination.
- Tool-call termination.
- Provider error.
- Unknown completion reason.

Do not map every nonstandard completion reason to successful completion.

Preserve meaningful distinctions where the target protocol can represent them.

### Error normalization

Implement canonical error categories for:

- Authentication failure.
- Invalid request.
- Unsupported feature.
- Privacy policy violation.
- No compatible model.
- No authorized destination.
- Rate limiting.
- Gateway overload.
- Provider unavailability.
- Timeout.
- Invalid provider response.
- Stream interruption.

Each inbound adapter must translate canonical errors into the expected protocol-specific response structure.

Do not expose raw provider error bodies if they may contain sensitive information.

Preserve existing privacy-safe error handling.

## 14. Phase 3.10 — Protect the privacy boundary

This is a mandatory security requirement.

Universal protocol translation must not introduce a mechanism that bypasses privacy detection or destination authorization.

### Complete payload coverage

Identify every externally transmitted content-bearing field, including:

- Messages.
- System instructions.
- Content blocks.
- Provider-specific extensions.
- Structured output descriptions.
- Tool descriptions.
- Tool arguments.
- Tool results.
- Attachments.
- Metadata containing free-form text.

Classify fields into:

- Content requiring privacy inspection.
- Explicitly validated non-content control fields.
- Sensitive operational credentials that must remain outside inference payloads.
- Unsupported fields that must be rejected.

Do not recursively redact every JSON string without understanding its purpose.

Blind redaction could corrupt:

- Model identifiers.
- Enum values.
- JSON schema property names.
- Protocol identifiers.
- Tool-call references.
- Required output constraints.

Implement schema-aware inspection and sanitization.

### Prepared request integrity

Extend the existing prepared-request authorization mechanism to protect all relevant AIR fields.

Include:

- Sanitized content.
- Effective privacy policy.
- Required capabilities.
- Validated extensions.
- Request context.
- Authorized destination constraints.
- Generation parameters where relevant to request integrity.

Outbound serialization may perform only approved transformations.

No adapter may introduce uninspected client-controlled content after authorization.

Do not allow hidden provider SDK retries, redirects, telemetry or fallback behaviour to bypass Aegis's controls.

### Mandatory privacy invariants

Verify:

- Blocked requests generate zero external inference calls.
- Unauthorized destinations receive no requests.
- Unsupported content cannot bypass privacy inspection.
- Provider extensions cannot bypass privacy inspection.
- Retries reuse the approved prepared payload.
- Fallback preserves all privacy restrictions.
- Cross-request placeholder restoration is impossible in tested cases.
- Raw prompts and secrets do not appear in logs, metrics, errors or audit records.

A privacy detection failure must remain distinguishable from a policy enforcement failure.

Do not claim that successful enforcement guarantees perfect sensitive information detection.

## 15. Phase 3.11 — Shared authentication and ingress security

Different SDKs use different authentication conventions.

Support appropriate client authentication mechanisms for the implemented protocols.

For example:

- OpenAI-compatible bearer authentication.
- Anthropic-compatible API key headers.
- Gemini-compatible API key authentication.

Verify actual behaviour against supported SDK versions.

All incoming credentials must resolve to Aegis authentication and authorization, not directly to upstream provider credentials.

The developer's gateway key must not be forwarded to external providers.

Provider credentials must remain deployment secrets.

Preserve or improve:

- Request body limits.
- Request read timeouts.
- Admission limits.
- Rate limiting.
- Request identifiers.
- Input validation.
- Safe error handling.

Authenticate before expensive parsing or local model execution wherever practical.

Apply equivalent limits across all inbound protocols.

Do not allow an alternative endpoint to bypass rate limits, privacy processing or authentication.

If a protocol supports credentials in query parameters, explicitly address leakage through URL logging or reject that authentication mechanism with documented SDK compatibility implications.

## 16. Phase 3.12 — Round-trip and cross-protocol fidelity

Universal protocol normalization must be tested for semantic correctness.

### Round-trip fidelity

For each supported protocol, verify:

```text
Native request
    -> AIR
    -> Original protocol request
```

All supported request semantics must be preserved.

Test:

- Message ordering.
- Message roles.
- Multiple content blocks.
- System instructions.
- Explicit generation parameters.
- Omitted optional parameters.
- Provider-specific extensions.
- Token limits.
- Stop sequences.
- Streaming preferences.

JSON objects do not need to be byte-for-byte identical if their semantics are equivalent.

### Cross-protocol fidelity

Verify:

```text
Protocol A
    -> AIR
    -> Protocol B
```

All required semantics must either:

- Be preserved through valid translation.
- Cause an explicit unsupported-feature error.

Do not use equality of generated natural-language responses as proof of translation correctness.

Inspect the actual serialized outbound request.

### Response fidelity

Verify:

```text
Provider response
    -> Canonical response
    -> Client protocol response
```

Ensure that supported clients correctly parse:

- Generated content.
- Completion status.
- Usage information.
- Stream termination.
- Error conditions.

Use property-based testing for representative generated request structures, stream partitions and mapping configurations.

## 17. Phase 3.13 — SDK compatibility testing

Test actual supported SDK versions rather than only manually constructed HTTP requests.

Pin SDK versions in development or integration-test dependencies.

### OpenAI SDK

Validate basic supported operations through:

```python
client = OpenAI(
    base_url="http://localhost:8000/v1",
    api_key="aegis-key",
)
```

### Anthropic SDK

Validate basic supported operations through:

```python
client = Anthropic(
    base_url="http://localhost:8000",
    api_key="aegis-key",
)
```

### Google GenAI SDK

Validate basic supported operations using the SDK's configurable endpoint and API key mechanisms.

Verify exact configuration syntax against the pinned SDK version.

### Required test scenarios

For each supported SDK, test:

- Buffered text inference.
- Streaming text inference.
- Multi-turn conversation.
- System instructions.
- Model alias selection.
- Automatic routing where supported.
- Maximum output token configuration.
- Authentication errors.
- Unsupported-feature errors.
- Privacy-blocked requests.
- Provider failures.
- Gateway overload.
- Timeout handling.

Use local recording mock providers for deterministic integration tests.

Live external inference is optional and subject to verified zero-cost provider access.

Document exactly which SDK operations are supported.

Do not advertise complete SDK compatibility when only text inference endpoints are implemented.

## 18. Phase 3.14 — Cross-protocol compatibility matrix

Create a machine-readable compatibility matrix covering inbound protocols, outbound adapters and supported features.

An illustrative matrix:

| Inbound | OpenAI-compatible outbound | Anthropic outbound | Gemini outbound |
|---|---|---|---|
| OpenAI | Supported subset | Supported subset | Supported subset |
| Anthropic | Supported subset | Supported subset | Supported subset |
| Gemini | Supported subset | Supported subset | Supported subset |
| Aegis canonical | Supported subset | Supported subset | Supported subset |

The actual matrix must be generated from implemented and tested capabilities.

For each combination, record:

- Buffered text support.
- Streaming support.
- System instructions.
- Generation configuration.
- Usage reporting.
- Error translation.
- Extension support.
- Known semantic limitations.
- Integration test status.

Distinguish:

- Implemented.
- Mock validated.
- SDK validated.
- Live provider validated.
- Unsupported.
- Not evaluated.

Use shared adapter contract tests to avoid unnecessary duplication, while retaining cross-protocol end-to-end coverage.

## 19. Phase 3.15 — Performance validation

The translation layer should remain lightweight.

Benchmark the additional overhead introduced by AIR normalization, capability filtering and response translation.

### Compare architectures

Measure:

1. Existing Phase 2 OpenAI-compatible path.
2. Phase 3 OpenAI inbound to OpenAI-compatible outbound.
3. Anthropic inbound to OpenAI-compatible outbound.
4. Gemini inbound to OpenAI-compatible outbound.
5. Supported native provider combinations.

Use matched prompts, configurations and deterministic mock providers for controlled comparisons.

### Measure

- Request parsing time.
- Inbound normalization time.
- AIR validation time.
- Extension validation time.
- Capability filtering time.
- Privacy preparation time.
- Routing time.
- Outbound serialization time.
- Response normalization time.
- Inbound response serialization time.
- Per-event streaming translation overhead.
- Time to first user-visible content.
- End-to-end latency.
- CPU utilization.
- Memory utilization.
- Throughput.
- Overload behaviour.

Report P50, P95 and P99 where the sample size supports meaningful interpretation.

Do not add overlapping execution durations as if they were sequential.

### Optimization restrictions

Do not:

- Add redundant privacy inference.
- Serialize and deserialize AIR repeatedly without justification.
- Copy entire messages unnecessarily.
- Buffer complete streaming responses.
- Introduce blocking work into the event loop.
- Remove validation to improve performance numbers.
- Introduce point-to-point translators merely because they appear faster theoretically.

Measure the actual bottleneck before optimizing.

A proposed initial target is less than 5 ms of additional median protocol translation overhead for short buffered requests on the existing benchmark hardware.

Treat this as an engineering target, not a guaranteed result.

## 20. Phase 3.16 — Provider configuration and developer experience

Adding a new provider that implements an already-supported API protocol should require configuration changes rather than new Python code.

For example:

```toml
[[providers]]
kind = "openai_compatible"
alias = "external-model"
destination = "external-provider"
base_url = "https://provider.example/v1"
provider_model = "CONFIGURED_MODEL"
api_key_env = "EXTERNAL_PROVIDER_API_KEY"
tier = "efficient"
streaming = true
```

The developer must explicitly authorize the destination through existing privacy configuration.

Provide clear documentation explaining:

- Inbound protocols versus outbound providers.
- How to configure a provider.
- How to select a model alias.
- How automatic routing works.
- How capabilities are declared.
- How provider-specific extensions are handled.
- How unsupported features are rejected.
- How to connect each supported SDK.
- How to implement a new adapter.
- How to add protocol mapping definitions.

Keep the simple deployment experience.

Do not require developers to write protocol mappings merely to configure an already-compatible inference endpoint.

## 21. Suggested repository structure

Adapt the existing layout incrementally.

```text
src/aegis/
├── domain/
│   ├── contracts.py
│   ├── capabilities.py
│   ├── content.py
│   ├── extensions.py
│   ├── events.py
│   └── errors.py
│
├── application/
│   ├── ports.py
│   ├── inference.py
│   ├── privacy.py
│   ├── routing.py
│   ├── guarded_execution.py
│   ├── parallel_analysis.py
│   └── stream_reconstruction.py
│
├── adapters/
│   ├── inbound/
│   │   ├── registry.py
│   │   ├── openai_api.py
│   │   ├── anthropic_api.py
│   │   ├── gemini_api.py
│   │   └── canonical_api.py
│   │
│   ├── outbound/
│   │   ├── registry.py
│   │   ├── openai_provider.py
│   │   ├── anthropic_provider.py
│   │   └── gemini_provider.py
│   │
│   ├── translation/
│   │   ├── engine.py
│   │   ├── mapping.py
│   │   ├── handlers.py
│   │   └── stream_state.py
│   │
│   └── http.py
│
└── protocols/
    ├── openai.toml
    ├── anthropic.toml
    └── gemini.toml

tests/
├── contracts/
├── protocols/
├── integration/
├── security/
└── existing regression tests

benchmarks/
├── runners/
├── datasets/
└── results/
    └── phase3/
```

This structure is illustrative.

Do not create unnecessary modules or move files solely to match this diagram.

Preserve clean architectural boundaries and keep the implementation understandable.

## 22. Testing requirements

Add comprehensive tests covering:

### AIR contract tests

- Valid and invalid requests.
- Optional parameter semantics.
- Unsupported content types.
- Required capability derivation.
- Extension validation.
- Prepared-request integrity.

### Translation engine tests

- Nested field mappings.
- Role mappings.
- List transformations.
- Missing required fields.
- Invalid types.
- Unknown fields.
- Invalid mapping configurations.
- Registered custom handlers.

### Provider contract tests

- Request serialization.
- Response normalization.
- Usage accounting.
- Error mapping.
- Generation limits.
- Streaming normalization.

### Security tests

- Unknown extension rejection.
- Sensitive information in extensions.
- Sensitive information in system instructions.
- Unsupported content rejection.
- Unauthorized destination attempts.
- Privacy policy consistency across protocols.
- Authentication consistency.
- Cross-request restoration.
- Mutation after privacy preparation.
- Unsafe adapter transformations.

### Streaming tests

- Arbitrary transport fragmentation.
- Multiple content blocks.
- Invalid event ordering.
- Missing termination events.
- Duplicate usage reports.
- Client cancellation.
- Mid-stream provider errors.
- Placeholder fragmentation.
- Bounded buffering.

### Compatibility tests

- Round-trip request fidelity.
- Cross-protocol request fidelity.
- Response serialization.
- Actual SDK parsing.
- All supported inbound/outbound combinations.

Use mocks and property-based tests where appropriate.

Run the existing quality checks:

```bash
uv run ruff check .
uv run ruff format --check .
uv run mypy src
uv run pytest
```

Do not remove or weaken existing regression tests.

## 23. External API budget

Phase 3 must not require paid inference.

Total monetary budget: $0.

Use:

- Existing deterministic mock providers.
- Recorded Phase 2 responses where applicable.
- Protocol fixtures.
- Actual SDK requests against a local gateway.
- Optional live Gemini free-tier validation.

Do not require Anthropic or OpenAI API keys to validate their protocol implementations.

Mock-based provider validation must not be represented as live provider validation.

Reuse Phase 2 budget controls for any live experiments.

Do not enable billing or exceed verified free-tier constraints.

## 24. Implementation sequence

Implement Phase 3 incrementally.

### Stage A — Canonical foundation

1. Review the completed Phase 2 implementation.
2. Document existing contracts and protocol limitations.
3. Design and implement AIR.
4. Extend prepared-request integrity.
5. Preserve existing API behaviour.
6. Run regression tests.

### Stage B — Translation infrastructure

1. Implement the shared translation engine.
2. Implement validated mapping definitions.
3. Extract the existing OpenAI inbound adapter.
4. Implement the canonical inbound adapter.
5. Verify round-trip fidelity.

### Stage C — Multi-protocol inbound support

1. Implement Anthropic Messages normalization.
2. Implement Gemini GenerateContent normalization.
3. Implement protocol-specific authentication.
4. Implement buffered response serialization.
5. Implement protocol-specific errors.
6. Test actual client SDKs.

### Stage D — Provider capability and outbound support

1. Extend the model capability registry.
2. Integrate capability filtering into routing.
3. Improve the generic OpenAI-compatible adapter.
4. Implement required native Anthropic functionality.
5. Implement required native Gemini functionality.
6. Verify cross-protocol buffered inference.

### Stage E — Universal streaming

1. Extend canonical streaming events.
2. Implement provider event normalization.
3. Implement protocol-specific event serialization.
4. Implement stream state validation.
5. Integrate placeholder reconstruction.
6. Test cancellation, buffering and failures.

### Stage F — Security and validation

1. Verify complete outbound content coverage.
2. Test extension-related privacy bypass scenarios.
3. Test all supported SDKs.
4. Generate the compatibility matrix.
5. Execute performance benchmarks.
6. Run complete regression tests.
7. Update documentation.
8. Produce the final Phase 3 report.

Each stage must be independently testable.

Do not attempt to replace the entire gateway in one large refactor.

## 25. Acceptance criteria

| Requirement | Expected result |
|---|---|
| Existing Phase 2 functionality | Preserved |
| Universal AIR | Implemented and versioned |
| OpenAI inbound text API | Supported |
| Anthropic inbound text API | Supported |
| Gemini inbound text API | Supported |
| Existing canonical API | Preserved |
| Declarative translation engine | Implemented for suitable mappings |
| Custom transformation handlers | Explicitly registered and validated |
| Generic OpenAI-compatible outbound adapter | Preserved and extended |
| Native provider adapters | Supported subsets implemented |
| Cross-protocol buffered inference | Validated |
| Cross-protocol text streaming | Validated |
| Required feature silently discarded | Zero in supported translation tests |
| Unauthorized outbound requests | Zero in tested cases |
| Extension-based privacy bypass | Zero in tested cases |
| Cross-request placeholder restoration | Zero in tested cases |
| Round-trip semantic fidelity | All supported contract tests pass |
| Unsupported features | Explicitly rejected |
| Actual SDK compatibility | Verified against pinned versions |
| Additional translation overhead | Measured and documented |
| Existing regression tests | All passing |
| Actual API expenditure | $0 |

Report every criterion as achieved, partially achieved, failed or not evaluated.

Do not fabricate results.

## 26. Required deliverables

Create the primary report:

```text
doc/PHASE_3_VALIDATION_REPORT.md
```

Additionally, create or update:

```text
doc/AIR_SPECIFICATION.md
doc/PROTOCOL_TRANSLATION.md
doc/PROVIDER_CAPABILITIES.md
doc/SDK_COMPATIBILITY.md
doc/PROTOCOL_SECURITY_MODEL.md
doc/PHASE_3_MIGRATION_GUIDE.md
```

Consolidate documents where appropriate rather than duplicating information.

### Phase 3 report contents

Include:

- Executive summary.
- Starting and final Git commits, where available.
- Architecture changes.
- AIR specification summary.
- Inbound protocol implementation.
- Outbound provider implementation.
- Declarative translation architecture.
- Extension handling.
- Capability-aware routing.
- Streaming event architecture.
- Privacy boundary changes.
- Compatibility matrix.
- SDK integration results.
- Round-trip fidelity results.
- Cross-protocol fidelity results.
- Security regression results.
- Performance measurements.
- Existing Phase 2 regression results.
- Known unsupported features.
- Failed experiments.
- Remaining limitations.
- Reproduction instructions.
- Recommended Phase 4 work.

Also provide:

- Example TOML configurations.
- Example SDK integrations.
- Machine-readable compatibility matrix.
- Benchmark results.
- Readable performance charts.
- Test results.
- Migration documentation.

## 27. Phase 3 scope restrictions

Do not:

- Introduce unnecessary microservices.
- Introduce Redis or Kubernetes.
- Rewrite the entire application.
- Replace the privacy engine.
- Replace Tamarillo without evidence.
- Train a new ML routing model during this phase.
- Introduce direct N × M protocol translators.
- Implement unrestricted extension passthrough.
- Use arbitrary executable configuration mappings.
- Silently discard unsupported request fields.
- Silently weaken safety or privacy settings.
- Forward uninspected content.
- Bypass capability validation.
- Expose provider credentials.
- Require paid APIs.
- Claim universal SDK feature compatibility.
- Implement multimodal or tool execution merely to increase feature count.

Text-based buffered and streaming inference across multiple protocols is the primary implementation target.

Design extension points for advanced features without advertising incomplete functionality.

## 28. Future development considerations

After Phase 3 is complete, assess the feasibility of:

- Cross-protocol tool calling.
- Structured output translation.
- Multimodal privacy inspection.
- Provider-native reasoning controls.
- Provider-specific caching semantics.
- Additional inbound protocols.
- Additional native provider adapters.
- Secure detection caching.
- Outcome-based model-specific routing.
- Lightweight learned routing models.
- Automated provider capability discovery.

Use Phase 2 and Phase 3 evidence to determine priorities.

Do not implement all future features as part of this milestone.

## 29. Final instructions

Aegis must become a protocol-independent inference gateway, not a collection of loosely connected API proxies.

The core architectural principles are:

- One universal intermediate representation.
- Multiple inbound protocol adapters.
- Multiple outbound provider adapters.
- Hybrid declarative and programmatic translation.
- Explicit capability negotiation.
- Preservation of supported request semantics.
- Typed and validated provider extensions.
- Canonical streaming events.
- Mandatory privacy enforcement.
- Provider-independent intelligent routing.
- Configuration-driven provider integration.
- Explicit rejection of unsupported functionality.

Provider independence must not come at the expense of privacy, semantic correctness or reliability.

Begin by inspecting the existing repository and completed Phase 2 work. Then implement the canonical representation and translation infrastructure incrementally.

Execute the tests and benchmarks necessary to establish that the architecture works.

Do not stop after producing architectural documentation or empty adapter interfaces.

Deliver a working, tested implementation of the supported multi-protocol inference paths.