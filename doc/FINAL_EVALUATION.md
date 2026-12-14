# Release evaluation

The results distinguish mock validation, historical replay, and a separate
live smoke test. Native Gemini passed **6/6** checks after the adapter fix:
buffered and streaming for the OpenAI, Anthropic, and Google GenAI SDKs.
The run counted six diagnostic reservations and six post-fix calls against
the owner-confirmed free tier, for **$0 external inference spend**. The broader
Phase 2 paired-outcome ledger was not resumed, and the smoke does not
establish live compatibility for other outbound providers.

## Historical outcome replay

Seven Phase 2 task pairs matched the same sanitized outbound messages in both
tiers and the classifier record. Six pairs had complete cost evidence for both
tiers; three of the seven failed the rubric on both models. On the six common-cost
pairs, Switchyard/always-capable, continuous routing, and always-efficient each
passed **3/6**. Continuous selected efficient for two requests, with estimated
cost `$0.006695` vs. `$0.008255` for Switchyard (18.9% lower; not the 20% exploratory
target). Always-efficient had an estimated cost of `$0.000307`. These are
retrospective tariff calculations on a small, partially graded cohort; the wide
Wilson intervals in the [paired measurements](../benchmarks/results/phase4/paired-outcomes.json)
do not demonstrate quality noninferiority or justify a default policy change.

| Acceptance area | Status |
|---|---|
| Pinned Tamarillo, Horizon, Presidio, CPU-only ONNX; no training | Achieved |
| Continuous scores, threshold boundaries, moderate-policy and fallback handling | Achieved |
| Better routing under the 10% incorrect-efficient constraint | Failed for the calibration-selected policy on both evaluation cohorts |
| Uncertainty and input selection; trusted head–tail; long-context bypass | Evaluated; no broad promotion supported |
| Fresh independently reviewed corpus | Partial: 261 frozen synthetic prompts; correlated template variants and no independent human annotation |
| Contextual detection including historical split email | Achieved on fixture; partial on the broader over-redaction and boundary trade-off |
| Strict universal sensitivity and request-scoped protection | Mock/regression validated |
| Provider-aware estimation and separate generation ceiling | Achieved; provider-tokenizer and broader usage evidence partial |
| Detection and complexity caches | Evaluated in repeated-history and exact-repeat workloads; opt-in |
| Admission, decoded-response/stream limits and cancellation handling | Mock/regression validated |
| AIR v1, pinned OpenAI/Anthropic/Google SDK and Phase 3 matrix | Mock/regression validated |
| Live Gemini cross-protocol inference | Six pinned SDK smoke paths passed against native Gemini |
| Cost–quality noninferiority and release-wide savings | Not established; historical paired replay only |
| Paid inference spending | $0 |

## Recommended settings

For backward compatibility leave `routing_strategy = "switchyard"` at its
application default. The existing single-provider TOML example deliberately
uses `lowest_cost`: with one candidate there is no useful classification
decision to make. Leave caches, contextual privacy, provider-aware ranking,
bypass and trusted truncation at their conservative defaults. Evaluate the
detection cache first for a deployment with repeated histories. Use the
[experimental configuration](../aegis.example.toml) only with deployment-specific
evidence; no calibrated threshold in this experiment is recommended as a
general production default.

See the [validation report](PHASE_4_VALIDATION_REPORT.md) for release checks,
reproduction and the scope of the historical replay.
