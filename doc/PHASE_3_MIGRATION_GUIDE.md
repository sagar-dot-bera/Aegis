# Phase 3 migration guide

Existing `/v1/inference` and OpenAI text callers can keep their URLs, request bodies and bearer key. Existing provider configuration—including `kind = "gemini"` for Google's OpenAI-compatible endpoint—and SQLite audit settings still work. No schema migration or new runtime SDK is required.

1. Deploy the new build and check `/ready`. Keep the previous build and known-good configuration available for rollback.
2. Make only the provider capability and destination changes you intend. Configuring a provider does not authorize its destination. Verify each model's supported generation controls and defaults before opting into extensions.
3. Point each client at the corresponding gateway endpoint using the [pinned SDK examples](SDK_COMPATIBILITY.md). Pass a registered alias or `auto`; do not pass an upstream credential to the gateway.
4. Run a non-sensitive buffered and streaming smoke test. Confirm usage handling and test failure behavior before enabling production traffic.

## Behavior to review

- Inference authentication failures now use the inference protocol's error envelope. Management endpoints retain their bearer authentication. OpenAI and canonical keep legacy SSE error delivery for inference-phase errors; Anthropic and Gemini return a native HTTP error before stream commitment and an SSE error afterwards.
- Context limits are applied to sanitized input in either cost mode. A request with no compatible permitted model fails without reaching a provider.
- Unknown input fields, ambiguous duplicate generation aliases and unsupported advanced features are rejected. Stop sequences cannot be rewritten as part of privacy enforcement. Native outbound adapters accept at most one leading system message. Use ordered text parts in that message if necessary.
- Extension capabilities are off unless explicitly configured per model. Deployment options and selection rules are in [provider capabilities](PROVIDER_CAPABILITIES.md); see [aegis.example.toml](../aegis.example.toml) for native and compatible configuration examples.

If rolling back, remove the new native provider kinds and any new capability, limit or pricing tables before using the old configuration parser. Existing provider credentials and audit data need not be changed.
