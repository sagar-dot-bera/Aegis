# Operations guide

## Deployment

For native provider configuration, protocol authentication and migration, see
the [Phase 3 migration guide](PHASE_3_MIGRATION_GUIDE.md). A provider destination
must be explicitly authorized regardless of which SDK is used.

Build the supplied Dockerfile and run it with a persistent writable mount for the optional SQLite audit database. Supply `AEGIS_API_KEY`, provider credentials and settings through a secret manager or deployment environment. Restrict network access with a reverse proxy and TLS; the container listens on all interfaces. Set a proxy request-body limit in addition to the application's parsed-message limits. Set privacy actions and allowed destinations explicitly; a private destination must be under your control and reachable using HTTPS.

Set `AEGIS_AUDIT_DB` when audit records are required and `AEGIS_AUDIT_RETENTION_DAYS` to the desired retention period. Retention cleanup occurs when new events are written; schedule external cleanup when the service can be idle. Back up and protect the database and its SQLite journal files. The service does not enforce a mandatory audit policy if the database setting is absent.

Use `/health` for process liveness and `/ready` for local initialization. Readiness does not check upstream connectivity. `/metrics` requires the gateway bearer key. Metrics and rate limits are process-local; use external aggregation and shared rate limiting for multiple workers or replicas. Cost figures are estimates only and omit missing usage.

## Privacy and local capacity

Normalization is an analysis-only view; outbound redaction and tokenization use the corresponding spans in the original message. Aegis does not join neighboring messages for privacy detection. Use explicit sensitivity policy when confidential values could be split across turns or be unrecognizable in isolation. Unquoted credential values stop at structural delimiters; quote values containing those delimiters.

`analysis_workers` and `analysis_pending_jobs` are total native budgets per process. By default both models share a pool. In Switchyard mode, a positive `classifier_analysis_workers` reserves that many of the workers (at least one must remain for privacy) and the same fraction of pending slots, rounded down, for classification. Lowest-cost mode uses the whole pool for privacy. Calibrate worker and per-model ONNX thread counts under actual mixed request load; additional threads consume more CPU and are not necessarily faster.

Local overload returns HTTP 503 `analysis_overloaded` for buffered requests. After SSE headers are sent it returns an error event with the same code, without a successful completion marker.

## Upgrades

Back up configuration and audit data, record the current image and model versions, then build and validate a replacement image in a staging environment. Review model license notices and configuration changes. Roll out the new image with the existing durable audit volume and verify readiness and a non-sensitive end-to-end request. Keep the prior image available for rollback. Check schema and compatibility notes before using an older version against data written by a newer one.

## Troubleshooting

- `/ready` returns 503: check the configured API key, provider settings, model artifacts and checksums, and audit database path and permissions. Avoid sharing environment files or credentials in diagnostics.
- A request is rejected by privacy policy: check the configured action and destination allowlists. `BLOCK` is the default. A destination must be approved independently for every fallback attempt.
- Routing is unavailable: confirm the alias, supported message roles and streaming capability, privacy destination list, provider health, and whether a process-local circuit is open. A circuit automatically closes after its configured interval.
- A stream ends without a completion marker: treat it as failed. Check provider compatibility and timeouts. Do not enable `stream_usage` unless the provider supports the OpenAI-compatible usage extension.
- Metrics lack token usage or cost: confirm the provider returned both token counts and that both per-million prices are configured. Interrupted streams and providers that do not report usage may be missing from estimates.

Provider credentials, request contents, and model output should not be placed in support logs. The current audit trail records fixed metadata and does not guarantee an outcome event after process termination or a failed cancellation write.
# Provider retries

Local adapter registries may receive `privacy_model_manifest` and
`classifier_model_manifest` JSON paths. A manifest identifies the adapter,
model and revision, license and attribution, model and tokenizer artifact
paths, SHA-256 digests, labels, input/output names and context limit. Paths are
relative to the configured model directory. The registry verifies the adapter
name, artifact paths and digests before invoking the adapter factory and passes
the parsed manifest to it. The adapter must independently validate its actual
tokenizer, labels, ONNX signatures and decoding; a manifest alone does not make
an arbitrary model compatible. The built-in Horizon and Tamarillo adapters
continue to require their hard-coded pinned default checksums, even when a
manifest is supplied. Review a replacement adapter and its source, license,
manifest and digests before registering it in the application composition.

`/ready` returns a safe reason code when startup fails: `audit_unavailable`,
`privacy_model_unavailable`, `classifier_unavailable`,
`provider_configuration_invalid`, or `no_providers`. Check the corresponding
configuration and pinned artifacts locally; the response does not include
exception details, credentials, or filesystem paths.

The optional circuit breaker is process-local. After its failure threshold, it
opens for the configured recovery interval, then permits one half-open probe.
A successful probe closes it, a transient failure reopens it, and cancellation
releases the probe slot. Different server processes maintain independent state.

Retries are disabled by default. When enabled, transport failures, HTTP 408,
429 and 5xx responses are retryable; authentication errors, other client
errors and unsupported response formats are not retried on the same provider.
Fallback can still use another authorized provider. Numeric `Retry-After`
values are capped at 30 seconds and the request deadline still applies. A
failed or timed-out request may already have been billed upstream, so retries
can incur duplicate charges. Streaming is never retried after output is emitted.
