# Inference API (prototype)

The contracts below describe the current implementation and may change before V1. Send `Authorization: Bearer <AEGIS_API_KEY>` for canonical inference, OpenAI inference and model listing. Native Anthropic and Gemini authentication and endpoint details are in [SDK compatibility](SDK_COMPATIBILITY.md). Responses include an `X-Request-ID` header. `/health` and `/ready` are unauthenticated; readiness indicates local initialization, not upstream availability.

## Requests

`POST /v1/inference` and `POST /v1/chat/completions` accept the same JSON body:

```json
{"model":"auto","messages":[{"role":"user","content":"Hello"}],"stream":false}
```

`model` is a nonempty configured alias or `auto`. `messages` is a nonempty array of objects with a `role` of `system`, `user`, or `assistant` and nonempty string `content`. OpenAI also accepts ordered text parts. `stream` is optional and defaults to false. Unknown fields, tools, and multimodal content are rejected. Every inference endpoint applies the same privacy and destination checks before transmission. A provider must declare streaming support to receive streaming requests.

Model aliases are limited to 256 characters, requests to 128 messages, and total message content to 100,000 characters. These validation limits do not replace a reverse proxy's request-body size limit. Upstream streams must use the adapter's valid termination: `[DONE]` after an OpenAI-compatible finish, `message_stop` after an Anthropic `message_delta`, or clean EOF after a validated Gemini finish. Incomplete or unsupported completions are treated as failures.

Both endpoints accept an optional positive integer `max_output_tokens` (aliases
`max_tokens` and `max_completion_tokens`; supply only one) and an optional
`temperature` from 0 to 2. `top_p` (0 to 1), `stop`/`stop_sequences`, and
explicit plain-text output are supported. See [translation rules](PROTOCOL_TRANSLATION.md)
for extension and adapter-specific restrictions. The gateway uses its configured `max_output_tokens`
(default 512) as both the default and upper bound. Larger requests are rejected
with HTTP 422 before reaching a provider. The chosen cap is used for context
fit and workload cost estimation. Gemini receives `max_tokens`; other providers
can set `output_token_parameter = "max_completion_tokens"` if needed.

Providers may declare `supported_roles` in their configuration; the default permits all three roles. Routing excludes models that do not support every role in the request. If no authorized compatible model remains, the gateway returns a routing error without contacting a provider.

## Responses

The neutral endpoint returns `model`, `content`, and `usage`. Usage is null or an object with `prompt_tokens` and `completion_tokens`, each potentially null if the provider did not report it. The compatible endpoint returns a chat completion object with one assistant choice and the same usage fields. Its supported subset does not cover all OpenAI API features.

A usable partial completion at the token cap is a success with
`finish_reason: "length"` (on the native response or done event; on the
compatible choice). Counts such as `total_tokens` and recognized cached-token
and reasoning-token details are returned when reported. Details are subsets,
not additional counts to add to prompt or completion totals. Missing or partial
usage is not treated as evidence of zero cost.

Authenticated `GET /v1/models` returns an OpenAI-style list of configured aliases permitted by the global privacy policy. The list does not guarantee that a model or upstream provider is available.

Validation failures return HTTP 422 with a protocol-specific error envelope. Privacy rejection returns 403, unsupported model features 422, and unavailable routing or readiness typically 503. Inference authentication failures return 401 in the corresponding protocol envelope; management authentication keeps its `detail` body. Error text does not echo rejected input.

## Streaming

When `stream` is true, responses use `text/event-stream`. The neutral endpoint emits JSON `data` events with `type` equal to `content` or `done` and a `content` string. The neutral terminal event includes reported usage. The OpenAI stream includes a reported usage chunk before `[DONE]` unless the client opts out. On compatible upstreams, `stream_usage: true` requests the `stream_options.include_usage` extension; enable it only where supported. Usage may still be absent. Once streaming begins, failures are reported as a protocol-specific event without a successful completion marker; HTTP status cannot change after headers are sent. Fallback is disabled as soon as the response starts being emitted.
## Request sensitivity

All inference protocols accept `X-Aegis-Sensitivity`. The canonical and
OpenAI-compatible inbound APIs additionally accept an optional body
`sensitivity` field. Values are `normal` (the
default), `confidential` (only destinations listed in `private_destinations`),
or `restricted` (block the request). These labels add restrictions to the
configured policy and cannot loosen it. When both controls are present, the
stricter applies. Duplicate headers and unknown values are rejected. The
header is not forwarded to providers. Clients should label confidential
content explicitly, including content that is not personally identifiable.

Authenticated ingress saturation returns 503 before the body is read. A body
read exceeding the deadline returns 408, and exceeding the byte limit
returns 413. Buffered upstream response limits produce a gateway error and a
limit breach in a committed stream never produces a success marker.
