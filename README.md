# Aegis

Aegis is a self-hosted, privacy-aware inference gateway for text requests. It
puts a local privacy and policy boundary in front of OpenAI-compatible,
Anthropic, and Google Gemini providers, while exposing one authenticated API to
client applications.

## What Aegis provides

- Local PII and secret detection using Horizon, Presidio, Unicode normalization,
  and deterministic rules.
- Policy actions: `allow`, `redact`, `tokenize`, `local_only`, and `block`.
- Destination authorization and capability-aware routing across configured
  providers.
- Optional local complexity classification for efficient/capable model choice.
- OpenAI-compatible, Anthropic, and Gemini text protocol adapters.
- Streaming response translation, bounded request/response sizes, retries, and
  circuit protection.
- Optional process-local metrics and privacy-safe SQLite audit events.
- Explicit sensitivity controls for requests that must stay private:
  `X-Aegis-Sensitivity: confidential|restricted`.

Aegis is a text gateway, not a general provider replacement. Detection is
probabilistic; confidential workflows should use explicit sensitivity labels and
conservative policy settings.

## Request flow

```mermaid
flowchart LR
    Client[Client SDK] --> Ingress[Authenticated bounded ingress]
    Ingress --> AIR[AIR request model]
    AIR --> Privacy[Local privacy analysis]
    AIR --> Complexity[Optional local complexity analysis]
    Privacy --> Policy[Policy and destination authorization]
    Complexity --> Router[Capability and cost router]
    Policy --> Router
    Router --> Provider[Configured provider adapter]
    Provider --> Restore[Response translation and authorized restore]
    Restore --> Client
```

Every outbound attempt is re-authorized. Caches may reuse local analysis, but
never skip policy evaluation, request signing, provider authorization, or vault
creation.

## Quick start

### Requirements

- Python 3.13+
- [uv](https://docs.astral.sh/uv/)
- A configured local model directory and at least one provider

### Install and configure

```bash
uv sync --dev
cp aegis.example.toml aegis.toml
uv run python scripts/download_model.py
```

Set `AEGIS_API_KEY` and provider credentials through environment variables or a
secret manager. Keep `aegis.toml` and `.env` out of source control. The example
configuration documents provider aliases, privacy rules, routing, limits, and
audit settings.

### Start the gateway

```bash
uv run aegis
```

The default listener is `127.0.0.1:8000`.

```bash
curl http://127.0.0.1:8000/v1/inference \
  -H "Authorization: Bearer $AEGIS_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"model":"auto","messages":[{"role":"user","content":"Hello"}]}'
```

Use `/health` for process liveness, `/ready` for configuration/model readiness,
and authenticated `/v1/models` to inspect configured aliases.

## Supported API surface

The documented contract is in [doc/api.md](doc/api.md). The gateway supports
the text subsets of:

- `POST /v1/inference`
- `POST /v1/chat/completions`
- `POST /v1/messages`
- Gemini GenerateContent
- `GET /v1/models`
- `GET /metrics`

Unsupported fields, media inputs, and unconfigured model aliases are rejected.
See [doc/SDK_COMPATIBILITY.md](doc/SDK_COMPATIBILITY.md) for client examples
and [doc/operations.md](doc/operations.md) for deployment and troubleshooting.

## Configuration essentials

Copy [aegis.example.toml](aegis.example.toml) and configure:

```toml
api_key_env = "AEGIS_API_KEY"
privacy_action = "redact"
allowed_destinations = ["google"]
routing_strategy = "switchyard"

[privacy_rules]
EMAIL = "tokenize"
PASSWORD = "block"
CONFIDENTIAL = "local_only"

[[providers]]
kind = "gemini"
alias = "gemini"
destination = "google"
provider_model = "YOUR_MODEL"
api_key_env = "GEMINI_API_KEY"
streaming = true
```

Environment variables override TOML values. Provider credentials must be
injected at runtime. For confidential traffic, send:

```text
X-Aegis-Sensitivity: confidential
```

`confidential` restricts routing to configured private destinations; `restricted`
blocks the request. These labels only add restrictions and cannot weaken the
configured privacy policy.

## Development

Run the complete verification suite:

```bash
uv run ruff check .
uv run ruff format --check .
uv run mypy src
uv run --locked --group sdk --with-requirements benchmarks/requirements.txt pytest tests benchmarks/tests
```

## Phase 4 results

[Read the validation report](doc/PHASE_4_VALIDATION_REPORT.md) or
[reproduce the evidence](benchmarks/results/phase4/README.md). The exact
historical routing baseline reproduced. Continuous threshold routing did
not meet the 10% incorrect-efficient limit on either evaluation cohort with
the calibration-selected settings, so Switchyard remains the application
default. The single-provider example deliberately uses lowest-cost routing.
Contextual privacy detected all 23 annotated characters in the historical
split-email fixture (up from seven), with additional false positives in the
broader synthetic suite. Contextual privacy and analysis caches remain opt-in.
The OpenAI, Anthropic, and Google GenAI SDKs passed live buffered and streaming
smoke checks against native Gemini. Other outbound providers were tested
against recording mocks, not live services.

Run the credential-free SDK demonstration:

```bash
uv run --locked --group sdk python -m benchmarks.runners.phase4_demo
```

It tokenizes a synthetic email, uses a deterministic classifier distribution
to select an eligible mock model, and restores the email in the OpenAI SDK
response. No model downloads or external inference are needed for this demo.

## Security and operational limits

- Never send real secrets or personal data to sample scripts or test providers.
- Treat model detection as a signal, not a guarantee of removal.
- Use TLS at the reverse proxy and keep the gateway off the public network
  unless access controls are in place.
- Set request and response limits appropriate to the deployment.
- Use durable storage only when audit retention is required; audit events never
  contain prompts, credentials, or model output.
- Provider pricing fields are comparison weights unless token usage is reported;
  they are not billing records.

Additional protocol, security, and deployment notes are available in:

- [doc/PROTOCOL_SECURITY_MODEL.md](doc/PROTOCOL_SECURITY_MODEL.md)
- [doc/PROTOCOL_TRANSLATION.md](doc/PROTOCOL_TRANSLATION.md)
- [doc/PROVIDER_CAPABILITIES.md](doc/PROVIDER_CAPABILITIES.md)
- [doc/operations.md](doc/operations.md)

## License and model notices

Review the licenses and attribution requirements for the pinned Horizon and
Tamarillo model artifacts before redistribution. Model download and checksum
verification are handled by [scripts/download_model.py](scripts/download_model.py).
