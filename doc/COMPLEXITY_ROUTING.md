# Complexity routing

Tamarillo runs locally on CPU and returns three probabilities. Direct threshold
routing uses `P(Hard) + 0.5 × P(Moderate)` as an **ordinal score**, not a model
success probability. Maximum class probability, top-two margin and normalized
entropy are tracked separately. Only the legacy Switchyard adapter uses the
legacy confidence-filtered hard probability; it never receives the ordinal
score in its `p_solve` compatibility field.

With low/high thresholds, the regions are `[0, low)`, `[low, high)`, and
`[high, 1]`. The default experimental moderate policy prefers capable models,
so changing the upper threshold changes classification but not binary tier
selection. Other moderate policies can prefer efficient below a separate ceiling,
require uncertainty checks, or delegate to legacy Switchyard. Missing, invalid,
timed-out and untrusted-truncated classifications prefer capable models **within
the eligible set**. The registry and guarded executor still enforce destination
authorization, aliases, capabilities, context windows, provider availability,
and circuit state. A tier order does not authorize a destination.

## Measured results

| Cohort and policy | Accuracy | Macro F1 | Easy routed efficiently | Moderate/hard routed efficiently |
|---|---:|---:|---:|---:|
| Historical holdout (385), Switchyard | 63.90% | .531 | 33.33% | 10.00% |
| Historical holdout, locked continuous | 81.82% | .815 | 100.00% | 21.43% |
| Historical holdout, continuous + all guards | 81.82% | .815 | 33.33% | 0.00% |
| Fresh (261), Switchyard | 62.45% | .561 | 10.00% | 0.00% |
| Fresh, locked continuous | 51.72% | .555 | 65.00% | 12.44% |
| Fresh, continuous + margin guard | 51.72% | .555 | 41.67% | 6.47% |
| Fresh, continuous + hard ceiling | 51.72% | .555 | 30.00% | 1.99% |

The 132 historical calibration prompts selected **0.52 / 0.88**, with no guard,
from a .02 grid. The constraint was at most 10% moderate/hard routed efficiently;
tie-breaks favored less hard under-routing, higher macro F1 and higher moderate
recall. The winning calibration policy failed the constraint on **both**
evaluation cohorts. Historical moderate recall rose from 0.71% to 50%, but fresh
hard recall fell from 89.17% to 41.67% under the continuous bucketing rule. Most
misclassified hard prompts landed in the moderate region and still routed
capably. The apparent fresh benefit of a hard-probability ceiling is
exploratory, not grounds to promote it using the same evaluation cohort.
Classification accuracy uses all prompts, including oversized abstentions.
Legacy classification metrics use top class before the legacy routing cutoff.

## Selection, truncation and bypass

- Default classification preserves the legacy unframed conversation. The explicit
  full-conversation selector adds role framing. `latest_user` selects only the
  latest user message; `latest_user_with_context` preserves system instructions
  and nearby history for reference cues and non-ASCII turns. Both exclude
  trailing assistant output. None changes the provider request or privacy input.
- At the 2,048-token limit, the pinned template reserves CLS and SEP; 511 content
  tokens come from the head and 1,535 from the tail. The mask matches the final
  sequence. Untrusted truncation never calls ONNX on the truncated representation.
  In the fresh trial, trusted truncation increased coverage to 100% but routed
  17.91% of moderate/hard and 2.50% of hard tasks to the efficient fixture tier.
  Important middle text is not preserved by this strategy.
- Bypass is optional and happens before classifier execution, not before privacy
  or context eligibility. The approximate full-request count missed six fresh
  requests at 4,000 exact Tamarillo tokens; on the historical cohort it triggered
  five times below that threshold. The capable replay bypassed 4.60% of fresh
  requests at 4,000, but those inputs already abstained before ONNX. The
  context-aware replay let the cheaper eligible fixture win and raised
  under-routing. The constrained skip fixture measures reduced classifier calls
  when opportunities are removed; its tier distribution is not an estimate for
  unrestricted traffic.

See [the provenance notes](../benchmarks/results/phase4/README.md) and the
[machine-readable report](../benchmarks/results/phase4/complexity.json) for
per-category, language, token-length and threshold results. These are rubric
comparisons, not observed downstream quality. Leave threshold routing, history
selection, trusted truncation and long-context bypass opt-in.
