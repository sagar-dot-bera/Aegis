# Aegis

Self-hosted privacy-aware inference gateway. OpenAI, Anthropic and Google GenAI clients can use supported text operations with configured OpenAI-compatible, Anthropic or Gemini providers after local privacy processing and destination authorization.

## What is Aegis?

Aegis is a gateway that sits between an application and one or more hosted AI
providers. It lets an organization keep privacy decisions in infrastructure it
controls while still using external inference services. Aegis is designed for
text chat and inference requests, not as a complete replacement for a provider
API or a guarantee that sensitive information can never be disclosed.

Typical uses include:

- Putting one privacy and authorization boundary in front of several AI providers.
- Redacting, tokenizing, blocking, or restricting requests that contain detected
  personal or confidential information.
- Routing requests between configured models based on privacy eligibility,
  capability, price weights, or the local complexity classifier.
- Exposing native text subsets so different SDKs can use the same configured
  Aegis model alias without choosing its upstream protocol.
- Keeping a small local audit trail of routing and outbound-attempt metadata
  without storing prompts, credentials, or model output in that audit trail.

## How it works

For each authenticated inference request, Aegis follows this general flow:

1. **Validate the request.** The gateway accepts the documented text-message
   subset, rejects unknown or unsupported fields, and assigns a request ID.
2. **Analyze locally.** The local Horizon privacy model, deterministic Presidio
   recognizers, Unicode/text normalization, and—when enabled—the Tamarillo
   complexity classifier inspect the request before it is sent anywhere.
3. **Apply policy.** Detected categories are mapped to configured actions such
   as `allow`, `redact`, `tokenize`, `local_only`, or `block`. The strongest
   overlapping action wins, and destination allowlists are checked for every
   provider attempt.
4. **Select an eligible destination.** Switchyard can choose between capable
   and efficient model tiers. Alternatively, `lowest_cost` orders eligible
   providers using configured pricing. A provider is excluded when it is
   unauthorized or cannot represent the requested features or limits.
5. **Forward the protected request.** Only the policy-approved representation
   is sent to the selected provider. Aegis supports a
   constrained response and streaming format and can fall back before output is
   emitted when the configured retry/fallback policy allows it.
6. **Record operational results.** Optional process-local metrics expose request
   outcomes and timing. Optional SQLite auditing records fixed metadata such as
   request IDs and event names; it does not record prompt contents or outputs.

The privacy model is probabilistic. A detector can miss sensitive content, so
explicit sensitivity labels and conservative policy settings are still needed
for confidential workflows. Normalization is used for analysis while edits are
mapped back to the original text so outbound redaction and tokenization preserve
message offsets.

## How people can use it

### 1. Run it locally for development

Install Python 3.13 and [uv](https://docs.astral.sh/uv/), download the pinned
local models, configure a gateway key and a provider, then start the service:

```bash
uv sync --dev
uv run python scripts/download_model.py
uv run aegis
```

Copy [aegis.example.toml](aegis.example.toml) to `aegis.toml` and replace the
placeholder values. Keep real keys in environment variables or a secret
manager. The server binds to localhost by default. Use `/health` for process
liveness and `/ready` for local model/configuration readiness.

Then call the gateway using the configured alias:

```bash
curl http://127.0.0.1:8000/v1/inference \
  -H "Authorization: Bearer $AEGIS_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"model":"auto","messages":[{"role":"user","content":"Hello"}]}'
```

Use non-sensitive prompts while testing. The complete request and response
contract is in [doc/api.md](doc/api.md).

### 2. Put it in front of an existing application

Configure the application to send its text requests to Aegis instead of directly
to a provider. Register one or more provider adapters, expose only the model
aliases clients are allowed to use, and set the global privacy action and
destination allowlist explicitly. Clients can use `POST /v1/inference`, the
supported subsets of `POST /v1/chat/completions`, `POST /v1/messages`, and
Gemini GenerateContent, plus authenticated `GET /v1/models`. See
[SDK examples](doc/SDK_COMPATIBILITY.md) and the [migration guide](doc/PHASE_3_MIGRATION_GUIDE.md).

For content that is confidential even when no detector recognizes it, clients
can send `sensitivity: "confidential"`; this restricts the request to configured
private destinations. `sensitivity: "restricted"` blocks the request. These
labels only add restrictions and cannot weaken the configured policy.

### 3. Deploy it as a private service

Build the supplied container, inject configuration at runtime, and publish port
8000 only through a trusted network or reverse proxy with TLS:

```bash
docker build -t aegis .
docker run --rm -p 127.0.0.1:8000:8000 \
  --env-file .env \
  -v "$(pwd)/aegis.toml:/app/aegis.toml:ro" \
  aegis
```

For production, mount durable storage if `AEGIS_AUDIT_DB` is enabled, set a
reverse-proxy body limit, use a shared rate limiter for multiple replicas, and
keep the previous image available for rollback. The detailed deployment and
troubleshooting guidance is in [doc/operations.md](doc/operations.md).

## Current status and validation

See the [Phase 3 validation report](doc/PHASE_3_VALIDATION_REPORT.md) for the
mock-backed SDK matrix, privacy regression evidence and benchmark results.

Aegis is an early prototype and its API may change before V1. The Phase 1
offline validation measured a hybrid detection F1 of 92.02% and 113 automated
tests in its documented environment, but those figures are historical and are
not a production accuracy or availability guarantee. Reproduce the baseline
before comparing changes. [doc/validation_phase_1_5.md](doc/validation_phase_1_5.md)
describes the next validation and optimization work: stronger normalization and
credential/financial detection, fresh held-out evaluation data, local inference
profiling, ONNX/window-batching experiments, and concurrent resource tuning.

Do not treat the validation dataset as an untouched final evaluation set, and do
not send real secrets or personal data to the sample scripts or test providers.

Install Python 3.13 and [uv](https://docs.astral.sh/uv/), then run `uv sync --dev` and `uv run aegis`. Configure the client key using the file or the `AEGIS_API_KEY` environment variable; do not commit it. The server binds to localhost by default. `/health` reports process liveness, while `/ready` indicates whether inference is usable. The preliminary `POST /v1/inference` requires `Authorization: Bearer <key>` and rejects unknown fields. Its contract may change after the feasibility gate.

`cost_mode = "token_estimate"` optionally ranks eligible models using configured per-million input and output prices. Input tokens are approximated as UTF-8 bytes plus eight tokens per message; output tokens use `estimated_output_tokens`. This is not provider billing or a guaranteed context-window bound: provider tokenization and formatting vary. Models with incomplete pricing sort after priced models; if all prices are unknown their order is deterministic. The default `price_weight` mode retains the existing ranking. Set `context_window` on each provider to filter clearly oversized estimates in token-estimate mode.

`privacy_default_entity_action` controls detected categories without an explicit `privacy_rules` entry. Its default is `allow` for compatibility with existing global policies; set it to `redact`, `local_only`, or `block` for a stricter default. Global sanitization still applies, and overlapping spans use the strongest applicable action: block, then redact, then tokenize. Local-only restricts the whole request to configured private destinations. Horizon's pinned labels include `PERSON`, `EMAIL`, `PHONE`, `PASSWORD`, and `SECRET`; `CREDIT_CARD` is normalized to `PAYMENT_CARD`. Detection is probabilistic, so these rules do not replace explicit protection for confidential content that is not detected.

Tamarillo's three scores correspond to strong model needed, moderate tie, and weak model sufficient. Predictions below `classifier_min_confidence` use the capable-first fallback. `routing_strong_threshold` controls how the strong score is translated to the Switchyard proxy `p_solve = 1 - score`; this is not a calibrated provider-specific probability of success. Choose thresholds using held-out downstream outcomes.

For a local model latency comparison, run `python scripts/benchmark_local_models.py --runs 20 --warmup 3 --workers 2 --threads 1`. The JSON output reports percentile latencies and environment details for sequential and concurrent model calls. Change `--prompt-repetitions`, `--workers`, and `--threads` to explore other workloads and CPU budgets. This benchmark excludes gateway, queueing and provider overhead; its percentiles from small runs are illustrative, not production performance claims. Detection character-level scoring is available with `python scripts/evaluate_detection.py tests/fixtures/detection_smoke.json` and includes leakage and over-redaction rates; the smoke fixture is not a representative held-out accuracy benchmark.

### Single-file configuration

Copy [aegis.example.toml](aegis.example.toml) to `aegis.toml` in the working directory, then set your gateway key, privacy policy and providers. The file is ignored by Git and excluded from Docker builds because it may contain secrets. You can set `api_key` directly in the file for a self-contained local setup, or use `api_key_env` to reference an environment variable (or a value in `.env`). Each provider supports the same choice. Never specify both on the same entry. For example:

```toml
api_key = "your-private-gateway-key"
privacy_action = "redact"
allowed_destinations = ["google", "provider-b"]
routing_strategy = "lowest_cost"

# Optional per-entity restrictions. Unlisted categories retain privacy_action.
[privacy_rules]
EMAIL = "tokenize"
API_KEY = "redact"
PASSWORD = "block"
CONFIDENTIAL = "local_only" # only destinations in private_destinations

[[providers]]
kind = "gemini"
alias = "gemini"
destination = "google"
provider_model = "YOUR_GEMINI_MODEL"
api_key_env = "GEMINI_API_KEY"
streaming = true

[[providers]]
kind = "openai_compatible"
alias = "provider-b"
destination = "provider-b"
provider_model = "YOUR_MODEL"
base_url = "https://provider.example/v1"
api_key = "your-provider-key"
```

All `AEGIS_` settings can be written as lowercase top-level TOML fields without the prefix; provider settings go in `[[providers]]` tables. To use another path, set `AEGIS_CONFIG_FILE` in the process environment or `.env`. A configured path must exist. Precedence is process environment, then `.env`, then TOML, then defaults. An `AEGIS_PROVIDERS` override replaces the entire file provider list. Environment references use the variable name only, not `${...}` interpolation. Restart Aegis after changing configuration. For containers, mount the configuration file at runtime and set `AEGIS_CONFIG_FILE` to its mounted path; do not bake credentials into an image. Protect files that contain direct keys, or use environment references supplied by your secret manager.

Run checks with `uv run ruff check .`, `uv run ruff format --check .`, `uv run mypy src`, and `uv run pytest`. `AEGIS_REQUEST_TIMEOUT_SECONDS` bounds the routing and provider workflow.

The selected privacy model is Horizon Labs' PII Redactor Small, pinned to revision `d68e6d89698de9bd91c1dadc49d16479024b7213`. Run `uv run python scripts/download_model.py` to download its CPU ONNX model, tokenizer and configuration into `models/horizon`; each file is SHA-256 checked at download and startup. The model is Apache-2.0 licensed; its publisher requests attribution to ai4privacy and NVIDIA for CC-BY-4.0 training data. See the [model card](https://huggingface.co/Horizon-Labs/pii-redactor-small) and its LICENSE and NOTICE before redistribution.

Privacy defaults to BLOCK. Configure `AEGIS_PRIVACY_ACTION` and JSON arrays in `AEGIS_ALLOWED_DESTINATIONS`, `AEGIS_PRIVATE_DESTINATIONS`, and `AEGIS_CONFIDENTIAL_TERMS`. `AEGIS_NER_THRESHOLD` controls model confidence. The model is a probabilistic detector and cannot guarantee removal of all sensitive information.

Configure `AEGIS_PROVIDERS` as a JSON array, for example:

```json
[{"alias":"auto","destination":"provider-a","provider_model":"model-name","base_url":"https://provider.example/v1","api_key":"YOUR_KEY","input_price":1,"output_price":1,"tier":"efficient"}]
```

### Google Gemini

For local testing, fill in `GEMINI_API_KEY` and `AEGIS_API_KEY` in the ignored `.env` file (or copy `.env.example` to `.env` first). Run `uv run aegis` from the project directory. Restart the gateway after changing the file; environment variables take precedence over `.env`. The sample sends requests to Google after redaction, which is probabilistic; use non-sensitive test prompts.

For a quick interactive test, run `uv run python scripts/test_gemini.py`. It uses `GEMINI_API_KEY` if set, otherwise prompts for it without echoing the key. It starts a temporary in-process gateway, loads the local privacy model, and sends your prompts to Gemini after redaction; press Enter on an empty prompt to quit. Use `--model MODEL_NAME` to select another model. This does not connect to an already running server or write keys to disk. Redaction is probabilistic, so use non-sensitive test prompts. Download the models first using the command above.

Gemini uses Google's OpenAI-compatible text endpoint through the dedicated `gemini` provider adapter. Create a Gemini API key in Google AI Studio and supply it through your environment or secret manager; do not put a real key in source control. In PowerShell, after setting `GEMINI_API_KEY` and `AEGIS_API_KEY` in the current environment, configure an example model available to your key:

```powershell
$env:AEGIS_ROUTING_STRATEGY = 'lowest_cost'
$env:AEGIS_PRIVACY_ACTION = 'redact'
$env:AEGIS_ALLOWED_DESTINATIONS = '["google"]'
$env:AEGIS_PROVIDERS = ConvertTo-Json -Compress -InputObject @(@{
  kind = 'gemini'; alias = 'gemini'; destination = 'google'
  provider_model = 'gemini-2.5-flash'; api_key = $env:GEMINI_API_KEY
  streaming = $true
})
```

Then start `uv run aegis` and send an authenticated text request to `/v1/inference` with model `gemini`. Choose a model supported by your key and region; the example may need updating. Gemini is a public external destination, so do not list `google` as private. Redaction is probabilistic and does not guarantee all sensitive information is detected. The integration has mock tests; live provider behavior and streaming still require verification using your key. Gemini-specific extensions, tools, images, audio, and native Gemini API formats are not supported.

Supply secrets through your deployment environment, and include the destination in `AEGIS_ALLOWED_DESTINATIONS`. URLs must use HTTPS. Both `/v1/inference` and `/v1/chat/completions` accept text messages and a configured alias; unsupported fields are rejected. Set `streaming` to `true` for providers supporting the documented text streaming subset. `/ready` reports whether the local models and provider configuration loaded, not whether the upstream service is reachable. Prices are comparison weights, not cost estimates. `AEGIS_MAX_CONCURRENT_REQUESTS` limits in-flight requests; `AEGIS_REQUEST_TIMEOUT_SECONDS` includes waiting for a slot.

Authenticated `GET /v1/models` lists configured aliases permitted by the global privacy policy. This list does not indicate provider availability; check `/ready` for local initialization status.

See the [prototype API contract](doc/api.md) for request, response, and error details.

Authenticated `GET /metrics` exposes process-local aggregate request outcomes, duration and provider-reported token counts. Counters reset on restart. Streaming usage is included only if the provider is configured with `stream_usage: true` and reports it before completion. For a synthetic detection smoke evaluation, run `uv run python scripts/evaluate_detection.py tests/fixtures/detection_smoke.json`. Supply a representative annotated JSON dataset to obtain meaningful results; offsets are Python character indices and the script reports character-level precision, recall, and F1. The smoke dataset is not evidence of production accuracy.

Metrics also include the number and total duration of routing decisions. Routing duration covers ordering eligible models, including local analysis when enabled; it excludes provider execution.

For offline classifier evaluation, run `uv run python scripts/evaluate_routing.py DATASET.json`. The dataset is a JSON array of objects with `text` and a labeled `tier` (`efficient` or `capable`). The report compares classifier tier accuracy at the chosen threshold with always-efficient and always-capable baselines. Labels must come from representative independent evaluation; this does not measure downstream answer quality or cost savings.

Set `AEGIS_AUDIT_DB` to a writable SQLite file to record fixed routing reasons, outbound attempts and observed outcomes. Each record contains only a generated request ID, timestamp, and fixed event name. If the database cannot initialize, readiness fails; if a pre-transmission event cannot be recorded, the attempt fails closed. Audit is disabled when the setting is absent. Protect and back up the database. Cancellation records are best effort and process termination can leave an attempt without an outcome; a failure recording an outcome cannot undo transmission or streamed content already delivered. Records do not capture usage or cost. For containers, mount durable writable storage for the database.

To estimate costs, set both `input_cost_per_million` and `output_cost_per_million` on each provider, using the same currency across providers. Metrics expose an aggregate estimate and the number of requests included. Estimates require both provider-reported token counts and omit unreported usage; configured routing price weights remain separate.

`AEGIS_PROVIDER_RETRIES` defaults to zero and permits up to five additional attempts per provider. Retries can duplicate upstream work or charges, including after an ambiguous network failure; enable only where that tradeoff is acceptable. `AEGIS_CIRCUIT_FAILURES` defaults to zero (disabled); a positive value opens a process-local circuit after that many provider failures for `AEGIS_CIRCUIT_RESET_SECONDS` (default 60). Circuits are not shared across workers and reset after restart. Every attempt is separately authorized and audited. Streaming retries and fallback stop after the first emitted event. The overall timeout includes retries and circuit handling.

For paired outcome evaluation, run `uv run python scripts/evaluate_outcomes.py DATASET.json`. Each JSON-array row supplies nonnegative `baseline_cost`, `gateway_cost`, `baseline_quality`, and `gateway_quality`, using comparable cost units and the same higher-is-better quality scale. The report compares total cost and mean quality; zero baseline totals yield null ratios. Results depend entirely on the supplied measurements and do not establish causation or statistical significance.

Optionally set `AEGIS_AUDIT_RETENTION_DAYS` to a positive number of days. Expired audit records are deleted when a new outbound attempt is recorded, in the same transaction. When unset, records are retained indefinitely; inactive installations require external cleanup if timely deletion is necessary.

The repository includes a container build that installs locked dependencies and downloads checksum-verified models during image construction. Build with `docker build -t aegis .`, then provide the documented `AEGIS_` settings through your deployment's secret injection and publish port 8000 as appropriate. The container listens on all interfaces inside the container; restrict host exposure to trusted networks. A network-isolated image smoke test passed health and readiness with a dummy Gemini configuration. Live upstream inference and a production deployment remain unverified.

The downloader also installs the Apache-2.0 Tamarillo Prompt Complexity Router Tiny EN, pinned to revision `1a6c1f8b5bafee6516dff9408c8616291c91deb5`. The classifier is English-only and its 2,048-token truncation and threshold require evaluation and calibration for the target workload. Microsoft Presidio adds deterministic detection with Unicode normalization. Local privacy and classifier analysis run concurrently with two worker threads and one ONNX intra-op thread per model. Run `uv run python scripts/benchmark_local_models.py` for a small warm-run comparison on the current machine. The routing service uses the pinned Switchyard 0.3.0 adapter to select among privacy-approved tiers. The classifier score is mapped to Switchyard's capability score as an operational proxy, not a calibrated probability.

`AEGIS_ROUTING_STRATEGY` defaults to `switchyard`. Set it to `lowest_cost` to order privacy-approved compatible models by the sum of configured input and output price weights without loading the classifier. These weights are not a token-adjusted cost estimate; choose consistent units across providers.

`AEGIS_REQUESTS_PER_MINUTE` optionally limits authenticated inference requests in a rolling 60-second window; zero disables the limit. This is a process-local limit shared by the configured client key and both inference endpoints. Deployments with multiple workers or replicas need a shared limit at their reverse proxy or gateway.
