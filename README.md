# Aegis

**Privacy-aware AI inference gateway built with Python and FastAPI**

Aegis is a self-hosted gateway that adds privacy filtering, policy enforcement,
provider routing, and protocol translation between applications and
OpenAI-compatible, Anthropic, and Google Gemini services.

Repository: [github.com/sagar-dot-bera/Aegis](https://github.com/sagar-dot-bera/Aegis)

## Why It Matters

AI gateways often send sensitive data directly to external providers. Aegis
creates a policy boundary before inference and keeps control of the request
afterward through destination authorization, response reconstruction, bounded
execution, and privacy-safe audit events.

## Key Features

- Detects PII, secrets, and sensitive text with local ONNX models, Microsoft
  Presidio, normalization, and deterministic rules
- Applies `allow`, `redact`, `tokenize`, `local_only`, and `block` policies
- Uses local Tamarillo complexity analysis and Nemo Switchyard to intelligently
  route requests across efficient and capable model tiers
- Filters routing candidates by configured destinations, provider capabilities,
  context windows, and availability before selecting a model
- Supports OpenAI-compatible, Anthropic, and Gemini request and streaming
  protocols
- Enforces authentication, request and response limits, retries, and circuit
  protection
- Adds `confidential` and `restricted` sensitivity controls for stricter routing
- Exposes health, readiness, model, metrics, and inference endpoints
- Runs privacy-safe audit events in process-local SQLite storage

## Architecture

```mermaid
flowchart LR
    Client --> Ingress[Authenticated API boundary]
    Ingress --> AIR[Normalized AIR request]
    AIR --> Privacy[Local privacy analysis]
    AIR --> Complexity[Tamarillo ONNX complexity analysis]
    Privacy --> Policy[Policy enforcement]
    Policy --> Eligible[Eligible authorized models]
    Complexity --> Router[Nemo Switchyard tier routing]
    Eligible --> Router
    Router --> Provider[Selected provider]
    Provider --> Restore[Response reconstruction]
    Restore --> Client
```

### Intelligent routing with Nemo Switchyard

Aegis combines its local Tamarillo ONNX classifier with Nemo Switchyard's
task-classification workflow to choose an order for eligible models. Providers
are assigned to `efficient` or `capable` tiers. The local complexity signal
guides Switchyard's selection across those tiers, allowing simpler requests to
prefer efficient models while keeping more capable options available when
needed.

Routing happens after destination, capability, and context-window checks, so
Switchyard only considers models that are eligible for that request. Provider
availability and circuit state also inform actual attempts; retries and
fallbacks remain within the authorized candidate set. When classification is
unavailable, Aegis uses a conservative capable-first fallback. Switchyard is the
default routing strategy; optional lowest-cost and experimental threshold
strategies are also available. See the [routing evaluation](doc/COMPLEXITY_ROUTING.md)
and [provider routing details](doc/PROVIDER_CAPABILITIES.md).

To enable Switchyard routing, configure providers in both tiers and set:

```toml
routing_strategy = "switchyard"

[[providers]]
alias = "fast-model"
tier = "efficient"

[[providers]]
alias = "strong-model"
tier = "capable"
```

The example shows the routing-specific settings; complete provider connection
details are in [aegis.example.toml](aegis.example.toml).

The implementation follows separated domain, application, and adapter layers.
Every outbound attempt is re-authorized; caching does not bypass policy,
provider authorization, or vault isolation.

## Engineering Highlights

- Built a strict, typed Python 3.13 application with FastAPI and Pydantic
- Integrated Horizon and Tamarillo ONNX inference with CPU execution providers
- Implemented streaming reconstruction for fragmented and byte-level responses
- Added bounded concurrency, provider fallback, and provider-specific circuit
  protection
- Designed privacy rules and sensitivity headers that cannot weaken configured
  policy
- Added Docker packaging and GitHub Actions checks for linting, formatting,
  type checking, unit tests, and benchmark properties
- Completed offline, Phase 1.5 optimization, protocol compatibility, and Phase
  4 validation runs

## Validation

The project includes reproducible synthetic benchmark suites and detailed
validation reports.

- Final Phase 4 verification: **304 tests passing**, zero failures and zero
  skips
- Strict Ruff and MyPy checks passed
- Contextual privacy recall reached **99.28%** in the frozen Phase 4 contextual
  suite, with precision tradeoffs measured as part of the evaluation
- Evaluated intelligent routing strategies against historical and fresh
  complexity cohorts; Switchyard remains the configured default
- Offline validation compared privacy, routing, concurrency, Docker, and
  gateway behavior without external inference
- OpenAI, Anthropic, and Google GenAI SDK paths passed live or mock-based
  compatibility checks according to the documented verification scope

Review the [Phase 4 report](doc/PHASE_4_VALIDATION_REPORT.md), the
[offline report](doc/OFFLINE_VALIDATION_REPORT.md), and the
[benchmark instructions](benchmarks/README.md).

## Technology Stack

`Python 3.13` · `FastAPI` · `Pydantic` · `ONNX Runtime` · `Presidio` ·
`Switchyard` · `HTTPX` · `SQLite` · `Docker` · `pytest` · `Ruff` · `MyPy` ·
`uv` · `GitHub Actions`

## API Surface

- `POST /v1/inference`
- `POST /v1/chat/completions`
- `POST /v1/messages`
- Gemini GenerateContent
- `GET /v1/models`
- `GET /health`
- `GET /ready`
- `GET /metrics`

See [API documentation](doc/api.md), [SDK compatibility](doc/SDK_COMPATIBILITY.md),
and [operations guidance](doc/operations.md).

## Run Locally

### Requirements

- Python 3.13+
- [uv](https://docs.astral.sh/uv/)
- At least one configured provider

```bash
uv sync --dev --group sdk
cp aegis.example.toml aegis.toml
uv run python scripts/download_model.py
uv run aegis
```

The default listener is `127.0.0.1:8000`. Configure provider credentials through
environment variables or a secret manager. Keep `aegis.toml` and `.env` out of
source control.

Example request:

```bash
curl http://127.0.0.1:8000/v1/inference \
  -H "Authorization: Bearer $AEGIS_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"model":"auto","messages":[{"role":"user","content":"Hello"}]}'
```

An example gateway configuration is available in
[aegis.example.toml](aegis.example.toml).

## Credential-Free Demo

```bash
uv run --locked --group sdk python -m benchmarks.runners.phase4_demo
```

The demo uses synthetic data and deterministic mock routing to demonstrate
tokenization and response restoration without model downloads or external
inference.

## Development

```bash
uv run ruff check .
uv run ruff format --check .
uv run mypy src
uv run --locked --group sdk --with-requirements benchmarks/requirements.txt pytest tests benchmarks/tests
```

## License and Model Notices

Review the licenses and attribution requirements for the pinned Horizon and
Tamarillo model artifacts before redistribution. Model setup and checksum
verification are implemented in [scripts/download_model.py](scripts/download_model.py).
