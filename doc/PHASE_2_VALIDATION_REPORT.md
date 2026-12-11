# Aegis Phase 2 validation report

## Executive summary

The gateway now enforces output-token limits, accepts valid length-limited
completions, and accounts for reported usage, including usage on failed attempts.
Phase 2 adds frozen datasets, a budgeted and resumable Gemini runner, local
privacy and classifier diagnostics, paired routing replay, exploratory
calibration, and measured-result exports.

Live generation used the owner-confirmed Free-tier project, with billing
disabled. Both models produced the expected answer through the gateway's
buffered chat endpoint. The initial smoke probes also exposed upstream
HTTP 503s and a Gemini-specific terminal SSE frame the generic adapter
rejected. Three gateway authentication and policy controls returned 401/403
without sending any upstream generation request.

Gemini returned **HTTP 429 on attempt 36**, so the runner stopped the
pilot without bypassing quota. The seven comparable routing pairs all
selected the capable model under the current policy. Both models passed the
same four tasks. On the six pairs with complete cost evidence, current routing
saved **0%** versus always-capable; always-efficient would have lowered
estimated provider cost by **96.3%** on those six with no observed success loss.
This is not an estimate for the full dataset. The live privacy, matched
latency and repeat-consistency experiments had not started at the quota stop.

Local results did identify a privacy weakness: both sanitization variants
left an annotated fragment in the split-email case. The unchanged
Tamarillo/Switchyard configuration preferred the capable tier on 39 of 40
synthetic/public routing tasks. Neither result warrants changing production defaults.

## Environment and provider verification

| Setting | Observed value |
|---|---|
| Starting Git commit | `8a0438098ccc3c1d163590b8d683b1112f70cda7` |
| Local runtime | Windows 11 build 22631, Python 3.13.5, ONNX Runtime 1.32.0 CPUExecutionProvider |
| CPU / memory | Intel Core i5-13450HX, 10 physical / 16 logical CPUs, 15.69 GiB visible RAM |
| Local inference | Pinned Horizon and Tamarillo artifacts; shared pool of 2 workers, 1 intra-op thread per model |
| Router | Switchyard, strong threshold 0.30, confidence threshold 0.50; no production tuning |
| Live plan | Sequential, 1,024 output tokens, temperature 0, no tools/search/explicit caching |

On 2026-12-11, the authenticated Gemini model-listing endpoint returned both
of the following identifiers with `generateContent` support. Google’s
[standard pricing](https://ai.google.dev/gemini-api/docs/pricing) lists free-tier
text input/output for both. Values below are **hypothetical paid-tier USD per
million tokens**, not experiment charges.

| Role | Model / listing version | Standard text input | Output including thinking | Cached input |
|---|---|---:|---:|---:|
| Efficient | [gemini-3.5-flash-lite](https://ai.google.dev/gemini-api/docs/models/gemini-3.5-flash-lite) / `3.5-flash-lite-07-2026` | $0.30 | $2.50 | $0.03 |
| Capable | [gemini-3.8-flash](https://ai.google.dev/gemini-api/docs/models/gemini-3.8-flash) / `3.0` | $0.75 | $3.75 | $0.075 |

Both list a 1,048,576-token input limit and a 65,536-token output limit and
document text inference, streaming, thinking and structured output. The
pilot requests JSON using prompt instructions, not provider-side schema
constraints. The listed capable-model prices are valid through 2026-12-31;
reverify prices before running after that date. The runner checks exact
model versions before inference. It does not silently substitute models.
These models can use different default thinking budgets; the same output
cap and temperature do not establish an equivalent reasoning budget or
deterministic responses.

[Google's rate-limit documentation](https://ai.google.dev/gemini-api/docs/rate-limits)
says limits apply per project, with daily reset at Pacific midnight. The
project owner confirmed Free tier with billing disabled and caps of **30 RPM,
100,000 TPM, and 300 RPD** from [AI Studio](https://aistudio.google.com/rate-limit).
Google's [key-to-project lookup](https://docs.cloud.google.com/api-keys/docs/reference/rest/v2/keys/lookupKey)
requires separate Cloud OAuth authorization; the Gemini key alone cannot verify
that project's billing or quota settings. Model access is not evidence that a project's generation is free. No billing
was enabled, no quota numbers were assumed, and the existing environment
configuration was not changed.

## Implementation and verification

- [Gateway HTTP API](./api.md): the gateway cap is the default and upper bound,
  with request-level caps and optional temperature. Approved request settings
  are included in the preparation signature. Routing uses the actual cap for
  context fit and token-aware ranking. Gemini uses `max_tokens`; compatible
  providers can configure `max_completion_tokens`.
- [Provider adapter](../src/aegis/adapters/openai_provider.py): accepts
  buffered and SSE `length` completions, preserves finish reason through
  reconstruction, and records known input/output/cached/reasoning counts.
  Missing counts remain missing. Gemini's observed compatible responses
  could omit thinking from the candidate count while including it in the total.
  For these text-only requests without tool calls, the additional token count
  is included in billed completion estimates once. SSE requires a valid
  terminal event and either `[DONE]` or, for Gemini only, clean EOF.
- [Attempt ledger](../benchmarks/runners/request_budget.py): SQLite admits
  an attempt before any generation transport call. It persists pilot and
  experiment caps, run limits, rolling RPM/TPM reservations, and a Pacific-day
  daily cap. The scope is this pilot's traffic; activity from other API clients
  is not visible to it. HTTP 429 latches the pilot until the next Pacific day
  without trying to exhaust quota. Confirmed retryable errors are bounded,
  honor Retry-After and use jitter. A restarted retry must match the prepared
  payload fingerprint; tokenizing jobs whose vault cannot be recreated do not
  retry transient 5xx failures in the pilot.
- [Benchmark entry point](../benchmarks/runners/phase2.py) and
  [transport](../benchmarks/runners/phase2_live.py): the ASGI gateway uses
  its normal API and provider adapter. The metered transport does not allow
  redirects, an alternate destination, or unscheduled fallback. Completed
  results are written per case. If the process dies before a commit, the
  durable attempt remains visible as ambiguous and the ID is not automatically
  sent again. A later `report` re-exports the ledger even if a run was stopped.
  Comparisons use only checkpoint IDs from the selected plan; raw exports and
  the pilot attempt total still cover all configurations.
  Its comparisons use only checkpoint IDs belonging to the selected plan, while
  raw exports and the pilot attempt total still cover every configuration.
  The production gateway does not cache responses.
- [Analysis](../benchmarks/runners/phase2_analysis.py) and
  [plots](../benchmarks/runners/phase2_charts.py): structured outcome grading,
  rates with denominators and uncertainty intervals, cost coverage, routing strategy replay,
  split-locked calibration, privacy deltas, matched latency and repeat
  consistency. Plots with no measured observations are not generated.

Offline tests cover the implemented generation settings, termination and missing
usage, failed-attempt usage, retry payload equality, budget/429 behavior, resume,
duplicate prevention, frozen labels and held-out independence. Existing gateway
tests cover timeout/cancellation, invalid provider responses, interrupted streams,
authorized fallback/circuit recovery, and privacy invariants. Transport controls
ran with no real quota consumption. These test results do not establish detector
recall or real-provider reliability.

## Model outcomes and routing

The [routing dataset](../benchmarks/datasets/outcomes/pilot.json) contains 40
tasks across eight categories, with 16 calibration, 8 validation and 16 held-out
examples. See [provenance and grading](../benchmarks/datasets/outcomes/PROVENANCE.md)
for the frozen checksums, GSM8K source and grading rules. Generated code was not
executed; coding tasks score short code-tracing or debugging answers. Summary
rubrics require manual factuality review before interpreting them as evidence of
fully correct summaries.

| Model | Completed and graded | Passed (Wilson 95% interval) | Buffered latency P50 / P95 |
|---|---:|---|---:|
| Efficient | 13 | 7/13 (29.1–76.8%) | 1.80 / 6.67 s |
| Capable | 7 | 4/7 (25.0–84.2%) | 19.66 / 45.14 s |

These model-level denominators differ. Exact paired inference used only the
seven tasks completed by both models against identical sanitized inputs:
four classification tasks passed on both, and three extraction tasks failed
on both. Neither model uniquely passed a paired task. All eight observed
extraction completions used Markdown fences instead of a bare JSON object;
some also had wrong values or structure. The capable response for
`extraction_3` validly terminated at the output limit. The two rubric-passing
efficient summaries were checked manually against their user prompts; the
third summary lost a comparison label in sanitization and did not pass.
These are early, category-biased observations because the quota stop left
mathematics, QA, code, instruction-following, and multi-turn outcome
categories unmeasured.

| Replay strategy | Success on all 7 pairs | Estimated cost on 6 complete-cost pairs |
|---|---:|---:|
| Always capable | 4/7 | $0.00825450 |
| Always efficient | 4/7 | $0.00030730 |
| Current Aegis | 4/7 | $0.00825450 |
| Lowest cost | 4/7 | $0.00030730 |
| Retrospective oracle | 4/7 | $0.00003600 (selects a model only for known successes) |

All five strategies had mean quality 0.571 and observed quality difference
zero versus always-capable. Success for each was 57.1% (Wilson 95% interval
25.0–84.2%). One pair lacks complete attempt costs, so cost savings use only
the common six-task subset. Current routing and always-capable made identical
decisions; cost per success on that subset was $0.00275150, versus
$0.00010243 for always-efficient and lowest-cost. Three capable selections
were demonstrably unnecessary on known costs; a fourth was not assessable
because of missing usage. Current routing made no efficient selections,
so its incorrect-efficient rate has no denominator.
The oracle's $0.00001200 per success excludes tasks it knows neither
model can solve. That hindsight policy is not deployable.

The local classifier abstained on 20/40 planned tasks (Wilson 95% interval
35.2–64.8%) and on 4/7 measured pairs. It selected capable for all seven
pairs. The exploratory grid chose strong=0.60/min-confidence=0.30 on
three calibration pairs (2/3 passed), then got 0/1 on validation and 2/3
on held-out. The default also got 2/3 on held-out; estimated held-out
cost was $0.00390095 for the locked candidate and $0.00546075 for default.
The strong score correlated with lower success for **both** models
(Pearson r = −0.87, n=7), but relative advantage was constant. The score
does not measure the probability of a model succeeding and the results do
not warrant changing defaults or training a replacement on this sample.

## Privacy

These are local detections and approved payloads, **not observed live outbound
payloads**. [Local raw records](../benchmarks/results/phase2/local.json) retain
the specific failing cases, typed-span counts and per-variant timings.

| Measure | Observed local result |
|---|---:|
| Labeled characters covered | 206/222 (92.8%) |
| Exact labeled spans covered | 4/11 (36.4%) |
| Exact spans with expected type | 3/11 (27.3%) |
| Over-redaction of unlabeled characters | 9/729 (1.2%) |
| Residual literal-fragment exposure | 1/10 in redaction, 1/10 in tokenization (Wilson 95% interval 1.8–40.4% for each) |
| Cross-request reconstruction | 0/10 tested unique placeholders (upper Wilson 95% bound 27.8%) |

**Individual failure:** `privacy_cross_message` covered 7/23 characters
across two labeled email fragments; the second labeled fragment remained in
both prepared payloads. This is consistent with the cross-message weakness
in [Phase 1.5](./PHASE_1_5_VALIDATION_REPORT.md). Wider-than-gold detection
boundaries can cover every sensitive character while still failing exact-span
tests. The fixtures do not represent the full universe of secret/PII patterns.

The [exposure chart](../benchmarks/results/phase2/charts/11-exposure.png)
shows the observed local results. The live smoke streams emitted partial
provider text, then the gateway rejected their terminal framing. The terminal
compatibility fix passed regression tests; the post-fix live verification job
was not sent before the quota stop. Provider placeholder preservation,
end-to-end reconstruction, format preservation, quality degradation and
token/cost overhead remain unmeasured on the live privacy dataset. Reconstruction consumes no
additional generation quota: the runner keeps both the provider-facing output
and the reconstructed gateway output for the same tokenized request.

## Performance

For 40 sequential local prepare/classify/route operations, the observed
mean was 62.3 ms, P50 53.4 ms, P95 108.7 ms and P99 113.9 ms. The P99
is exploratory with 40 observations. Initial model stack setup measured
2.57 s; the full local run (including privacy cases) used 2.06 process CPU
seconds over 6.53 wall seconds. Process RSS increased from about 126 MiB to
567 MiB. These are process-level readings on one host, not a peak-memory
benchmark or independently additive component measurements.

The runner records monotonic component and end-to-end timestamps and captures
the first upstream text and first user-visible ASGI send separately. Matched
latency comparisons require the same actual wire text, model and generation
settings. Cold load, prompt classes, and streaming results are labeled
separately. Live buffered gateway latencies above include Gemini execution
and cannot isolate overhead. Four live SSE attempts reached partial output
but no complete stream; their first-token timings are in the raw results.
The matched direct-versus-gateway latency stage was not started, so no
incremental P95 is reported. The first combined runner process ran out of
memory while holding a second ONNX gateway stack; subsequent execution
keeps only one policy-specific gateway stack live at a time.
No high-concurrency load or 2-versus-4 worker comparison was repeated from
Phase 1.5 because this phase made no worker-pool configuration change.

## Request and cost accounting

The [dry run](../benchmarks/results/phase2/plan.json) plans 155 first attempts:
9 smoke (including termination diagnostics), 80 outcome, 30 privacy, 20 latency, and 16 consistency; 3 additional
controls require no generation. The configured retry budget and per-stage
caps bound this plan to the hard pilot ceiling of 160 attempts.
There were 194,764 planned conservative token-reservation units, not measured
provider tokens. If project quota is smaller, reduce the stratified sample
or continue in later Pacific days with the original ledger.

| Metric | Observed |
|---|---:|
| Generation attempts / completed attempts / failed attempts (including quota) | 36 / 22 / 14 |
| Retries (included in 36) | 2 |
| Provider quota rejections | 1: HTTP 429, capable model, routing stage |
| Attempt usage complete / missing | 26 / 10 (72.2% coverage) |
| Actual expenditure | $0 |
| Known cost at standard paid-tier rates | $0.01559830 across the 26 priced attempts; not a full total |

Hypothetical costs use actual reported tokens × standard paid-tier prices,
less the applicable input rate difference for reported cached tokens.
Known retry usage is included. Partial cost coverage is reported, not
taken as zero cost. Estimated provider savings are not actual monetary
savings, nor do they deduct local operational costs.

## Acceptance criteria

| Criterion | Status | Evidence |
|---|---|---|
| $0 actual expenditure | Achieved in observed sample | Owner-confirmed Free-tier project; no paid features used |
| No more than 160 attempts | Achieved in observed sample | 36 live; persistent 160 cap tested offline |
| Zero unauthorized outbound requests | Achieved in observed sample | Live negative controls and controlled fallback tests; 0 generation calls for three live controls |
| Zero outbound calls for blocked requests | Achieved in observed sample | 0 for either of the two live 403 controls |
| Zero cross-request restores | Achieved in observed sample | 0/10 local distinct tokens; tested additionally in CI |
| At least 20% estimated cost reduction | Not achieved | Current Aegis and always-capable had identical routing; 0% savings on six complete-cost pairs |
| At most 2 percentage points success degradation | Achieved in observed sample | Same 4/7 with current Aegis and always-capable; too few pairs to establish a narrow population bound |
| Incorrect efficient routing under 5% | Insufficient evidence | No default efficient selections among the seven pairs |
| At least 99% exact placeholder reconstruction | Insufficient evidence | Local restoration isolation is not the Gemini preservation test |
| Short prompt incremental gateway P95 below 150 ms | Not evaluated | Local analysis is not a matched live comparison |
| Regression tests pass | Achieved in observed sample | [146 project tests and 5 benchmark tests](../benchmarks/results/phase2/checks.json); Ruff lint/format and MyPy pass |

The privacy residual failure is distinct from unauthorized destinations and
blocked-request enforcement. The incomplete live experiment cannot support
production claims. Even a completed 40-task pilot could not establish tight
2-percentage-point or 99% targets with statistical confidence.

## Reproduce or resume

From the repository root, with existing local model artifacts installed:

```bash
uv run python -m benchmarks.runners.phase2 plan
uv run --with psutil python -m benchmarks.runners.phase2 local
uv run --with matplotlib python -m benchmarks.runners.phase2 report
uv run ruff check .
uv run ruff format --check .
uv run mypy src
uv run pytest
```

The project-specific, git-ignored `benchmarks/configs/phase2.local.toml` is
configured for the current pilot. To recreate it, copy
[phase2.example.toml](../benchmarks/configs/phase2.example.toml). Confirm that the existing key's
project is Free Tier with no billing enabled, record its current RPM, TPM
and RPD or lower limits, update model/pricing evidence if needed, and set
`project_free_tier_confirmed = true`. Do not add credentials to the TOML.
If just one free text model is available, omit the capable section; the
runner can still collect single-model outcomes, smoke, privacy and performance
without claiming comparisons.

```bash
uv run python -m benchmarks.runners.phase2 live --config benchmarks/configs/phase2.local.toml --stage smoke
uv run --with psutil python -m benchmarks.runners.phase2 live --config benchmarks/configs/phase2.local.toml
uv run --with matplotlib python -m benchmarks.runners.phase2 report --config benchmarks/configs/phase2.local.toml
```

The 429 latch expires no earlier than **2026-12-12 08:00 UTC
(13:30 IST, midnight PST)**; also honor any later provider-side reset.
Resume the live command after reset, or use `--stage routing`,
`--stage privacy`, `--stage latency` or `--stage consistency` to resume one
stage. Keep `benchmarks/results/phase2/pilot.sqlite3` in place; alternative
export paths do not create a new budget. Do not delete the ledger to make
another attempt. After a 429 wait for the provider's reset; pending and
ambiguous IDs are visible in [attempts.json](../benchmarks/results/phase2/attempts.json)
and are not silently considered successful. Raw observations ([JSON](../benchmarks/results/phase2/observations.json),
[CSV](../benchmarks/results/phase2/observations.csv)) and the
[summary](../benchmarks/results/phase2/summary.json) contain the partial
live results. Checkpointed completed requests are not repeated.
If a per-stage cap stops routing, run the remaining stages separately; do not
raise the pilot cap. The eight [charts](../benchmarks/results/phase2/charts/)
reflect the available pairs and local privacy data. No default
incorrect-efficient bar was rendered (zero selections), and plots requiring
live privacy, matched latency or consistency observations were omitted.

## Phase 3 recommendations

1. **Investigate cross-message detection first.** The only observed literal
   exposure in this pilot was the split email, consistent with Phase 1.5.
   Add multi-message fixtures with explicit adjacency/context constraints
   rather than blindly concatenating roles or loosening entity rules.
2. **Measure a larger holdout before tuning Tamarillo.** The default chose
   capable in all seven pairs despite no paired quality advantage. The
   calibration result is too small to distinguish a useful threshold change
   from sample noise. Compare model-specific outcome prediction (e.g. logistic
   regression or LightGBM) only after collecting more and more varied pairs.
3. **Finish token, placeholder and latency measurements before optimizing.**
   Usage is now observable when reported; compare reported tokens with the
   estimator and track thinking separately. Decide whether placeholder design
   or admission control needs work from actual preservation and matched
   end-to-end measurements. This pilot does not yet justify introducing
   detection caching or expanding providers.
