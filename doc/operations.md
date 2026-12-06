# Operations guide

## Deployment

Build the supplied Dockerfile and run it with a persistent writable mount for the optional SQLite audit database. Supply `AEGIS_API_KEY`, provider credentials and settings through a secret manager or deployment environment. Restrict network access with a reverse proxy and TLS; the container listens on all interfaces. Set a proxy request-body limit in addition to the application's parsed-message limits. Set privacy actions and allowed destinations explicitly; a private destination must be under your control and reachable using HTTPS.

Set `AEGIS_AUDIT_DB` when audit records are required and `AEGIS_AUDIT_RETENTION_DAYS` to the desired retention period. Retention cleanup occurs when new events are written; schedule external cleanup when the service can be idle. Back up and protect the database and its SQLite journal files. The service does not enforce a mandatory audit policy if the database setting is absent.

Use `/health` for process liveness and `/ready` for local initialization. Readiness does not check upstream connectivity. `/metrics` requires the gateway bearer key. Metrics and rate limits are process-local; use external aggregation and shared rate limiting for multiple workers or replicas. Cost figures are estimates only and omit missing usage.

## Upgrades

Back up configuration and audit data, record the current image and model versions, then build and validate a replacement image in a staging environment. Review model license notices and configuration changes. Roll out the new image with the existing durable audit volume and verify readiness and a non-sensitive end-to-end request. Keep the prior image available for rollback. Check schema and compatibility notes before using an older version against data written by a newer one.

## Troubleshooting

- `/ready` returns 503: check the configured API key, provider settings, model artifacts and checksums, and audit database path and permissions. Avoid sharing environment files or credentials in diagnostics.
- A request is rejected by privacy policy: check the configured action and destination allowlists. `BLOCK` is the default. A destination must be approved independently for every fallback attempt.
- Routing is unavailable: confirm the alias, supported message roles and streaming capability, privacy destination list, provider health, and whether a process-local circuit is open. A circuit automatically closes after its configured interval.
- A stream ends without a completion marker: treat it as failed. Check provider compatibility and timeouts. Do not enable `stream_usage` unless the provider supports the OpenAI-compatible usage extension.
- Metrics lack token usage or cost: confirm the provider returned both token counts and that both per-million prices are configured. Interrupted streams and providers that do not report usage may be missing from estimates.

Provider credentials, request contents, and model output should not be placed in support logs. The current audit trail records fixed metadata and does not guarantee an outcome event after process termination or a failed cancellation write.
