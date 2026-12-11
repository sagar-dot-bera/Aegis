# Inference API (prototype)

The contracts below describe the current implementation and may change before V1. Send `Authorization: Bearer <AEGIS_API_KEY>` for inference and model listing. Responses include an `X-Request-ID` header. `/health` and `/ready` are unauthenticated; readiness indicates local initialization, not upstream availability.

## Requests

`POST /v1/inference` and `POST /v1/chat/completions` accept the same JSON body:

```json
{"model":"auto","messages":[{"role":"user","content":"Hello"}],"stream":false}
```

`model` is a nonempty configured alias. `messages` is a nonempty array of objects with a `role` of `system`, `user`, or `assistant` and nonempty string `content`. `stream` is optional and defaults to false. Unknown fields, tools, multimodal content, and other OpenAI parameters are rejected. Both endpoints apply the same privacy and destination checks to every message before transmission. A provider must explicitly declare `streaming: true` to receive streaming requests.

Model aliases are limited to 256 characters, requests to 128 messages, and total message content to 100,000 characters. These validation limits do not replace a reverse proxy's request-body size limit, since the body is parsed before validation. The upstream streaming subset requires a `stop` or `length` finish reason followed by `[DONE]`. Gemini can also end at clean EOF after a validated terminal event. Incomplete or unsupported completions are treated as failures.

Both endpoints accept an optional positive integer `max_output_tokens` (aliases
`max_tokens` and `max_completion_tokens`; supply only one) and an optional
`temperature` from 0 to 2. The gateway uses its configured `max_output_tokens`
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

Validation failures return HTTP 422 with `{"error":{"code":"invalid_request","message":"Request validation failed."}}`. Privacy rejection returns 403, and unavailable routing or readiness 503, using the same error envelope. Authentication failures return HTTP 401 with a `detail` field. Error text does not echo rejected input.

## Streaming

When `stream` is true, responses use `text/event-stream`. The neutral endpoint emits JSON `data` events with `type` equal to `content` or `done` and a `content` string. If a provider configured with `stream_usage: true` reports usage, the neutral done event contains a `usage` object and the compatible stream includes a usage chunk before `[DONE]`. This setting requests the OpenAI-compatible `stream_options.include_usage` extension and must only be enabled for providers that support it. Usage may still be absent. Once streaming begins, failures are reported as a JSON `data` event with error code `stream_failed` and the stream ends without a success marker; HTTP status cannot be changed after headers are sent. Clients must treat missing completion markers and error events as failures. Fallback occurs only before a response event has been emitted.
# Request sensitivity

Both inference endpoints accept an optional `sensitivity` field: `normal` (the
default), `confidential` (only destinations listed in `private_destinations`),
or `restricted` (block the request). These labels add restrictions to the
configured policy and cannot loosen it. Clients should label confidential
content explicitly, including content that is not personally identifiable.
