# Protocol translation

The endpoint selects the inbound protocol explicitly. Inbound adapters validate wire shape and convert it into AIR. The same routing and privacy workflow executes all requests. Outbound factories serialize the approved AIR request to a configured provider and normalize its response back to AIR. Ingress serializers then write the originating protocol. There is no direct translator between pairs of protocols.

## Declared and procedural mappings

The packaged [protocol mappings](../src/aegis/adapters/protocol_mappings.toml) describe simple generation fields and the Gemini role vocabulary. The [mapping engine](../src/aegis/adapters/translation.py) supports typed nested paths, required/optional/nullable fields, explicit defaults and the allowlisted `enum` and `enum_list` handlers. Definitions load and validate when the application is created. Duplicate/overlapping paths, unknown handlers and missing required coverage fail at startup. Maps are source-controlled deployment data; no request can supply a map.

Content parts and system instructions, generation aliases, stop sequences, extensions, usage, errors and streaming state are explicitly implemented in Python. This separates field extraction from transformations that need semantic checks. Ingress rejects unknown fields instead of forwarding them.

| Input feature | Translation rule |
| --- | --- |
| Text blocks | Preserve order; native providers with separate system fields require at most one leading system message. Privacy may replace text across adjacent blocks within one message and omit a fully consumed block on output. |
| Explicit plain text / one candidate | Equivalent to the single plain-text output used by all implemented adapters. Native Gemini can send `text/plain` explicitly. |
| Token limits | Send the approved ceiling/value using the selected adapter's parameter. OpenAI-compatible token accounting depends on whether the deployment selects `max_tokens` or `max_completion_tokens`; a ceiling is not a promise of identical tokenization. |
| OpenAI `reasoning_effort` | `low`, `medium`, `high`; OpenAI-compatible models explicitly configured for it only. No reasoning content is returned. |
| Anthropic top-level `cache_control` | `{"type":"ephemeral"}`; native Anthropic only. Block-scoped caching and custom TTLs are rejected, not lifted to request scope. |
| Gemini `thinkingConfig` | Integer `thinkingBudget` with `includeThoughts` absent or false; native Gemini model opt-in only; exact supported budgets are model-specific. |
| Gemini safety settings, schema/JSON output, tools, media | Unsupported and rejected. No setting is silently weakened, erased or forwarded unchecked. |

The canonical equivalents are `extensions.openai.reasoning_effort`, `extensions.anthropic.cache_control` (the string `"ephemeral"`) and `extensions.gemini.thinking_budget`. An extension that cannot be serialized by an authorized candidate fails compatibility checks. There is no best-effort mode.

## Extending the gateway

For an existing compatible API, add a provider in TOML; no mapping changes are needed. To add a genuinely new protocol, register its ingress endpoint/parser or outbound factory, declare implemented capabilities, use the shared provider port and route it through the guarded executor. Add only validated extraction rules for simple native fields; register any new handler directly in the allowlist and validate its input and output. Add contract tests for accepted fields, rejected variants, reconstruction, malformed streams and cross-protocol semantics. Do not expose additional content until it has an explicit privacy classification and authorization path.
