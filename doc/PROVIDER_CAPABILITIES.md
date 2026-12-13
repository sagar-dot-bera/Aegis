# Provider capabilities and routing

| Provider kind | Wire endpoint | Extensions |
| --- | --- | --- |
| `openai_compatible` | Configured HTTPS API prefix + `/chat/completions` | Configured `openai_reasoning`; `stream_usage` opt-in |
| `gemini` | Fixed Google OpenAI-compatible endpoint | Legacy usage normalization and optional `stream_usage` |
| `anthropic` | `https://api.anthropic.com/v1/messages` by default | Configured `anthropic_cache` |
| `gemini_native` | Google Generative Language `v1beta`, or a configured HTTPS prefix | Configured `gemini_thinking` |

The text subset covers buffered inference, system messages, sampling, stops and token limits. Enable streaming per model. Use `[providers.capabilities]` to disable supported features on a model or opt in to an implemented extension. Declaring an unimplemented capability true is invalid. Capability declarations are operator assertions about the deployed model, not automatic upstream discovery. Check model-specific parameter combinations and token-budget semantics against its provider before enabling it.

Routing intersects alias, allowed destination, role support, required capabilities, serializer constraints and output limit. Context estimates are checked on sanitized input. Circuit state controls actual attempts. Eligible models retain the existing price/Switchyard policies; the classifier is skipped when only one model is eligible. `auto` considers eligible registered aliases unless an explicit `auto` registration exists. The source SDK is not a provider preference. Retries/fallback use only the filtered models, recheck authorization, and cannot switch after partial output.

Use `[providers.limits]` for `context_window` and `max_output_tokens`, and `[providers.pricing]` for per-million prices. Legacy flat fields remain valid; conflicting values fail validation. Context is an estimate, not a tokenizer-accurate safety bound. See the [configuration example](../aegis.example.toml) and [migration guide](PHASE_3_MIGRATION_GUIDE.md).
