# Aegis — Phase 4.5: Implementation Fixes, Experimental Validation and Final Release

## 1. Context

Aegis Phase 4 implementation is largely complete.

The reviewed repository commit is:

```text
0300edcb1b37e15865f3d945463a8fcca856832d
```

Inspect the latest repository before proceeding, since additional changes may have been committed.

The existing implementation includes:

- Continuous Tamarillo difficulty scoring.
- Two-threshold complexity classification.
- Direct threshold-based routing.
- Uncertainty estimation.
- Context-aware classification input selection.
- Head-tail token truncation.
- Long-context classifier bypass.
- Cross-message privacy detection.
- Universal sensitivity headers.
- Provider-aware token estimation.
- Expected output length estimation.
- Privacy detection caching.
- Complexity classification caching.
- Bounded ingress admission.
- Buffered and streaming upstream response limits.
- Phase 4 regression tests.

However, the repository does not yet contain sufficient Phase 4 experimental evidence.

The objective of this task is to fix implementation issues, complete experimental validation and prepare Aegis for its final portfolio-ready release.

This is primarily a validation and optimization task, not a new feature-development phase.

---

## 2. Global constraints

- Do not train or fine-tune any model.
- Retain Tamarillo, Horizon, Presidio and ONNX Runtime.
- Preserve AIR v1 and Phase 3 protocol compatibility.
- Do not introduce additional pretrained models.
- Do not introduce new infrastructure or major dependencies.
- Do not add multimodal inference, tool calling or dashboards.
- Preserve CPU-only local model execution.
- Do not weaken privacy policies.
- Do not require paid inference APIs.
- Actual external inference expenditure must remain $0.
- Do not fabricate measurements or experimental results.
- Prefer correcting existing implementations over rewriting them.
- Do not enable experimental features by default without supporting evidence.

Read `doc/PHASE_4.md` as the authoritative Phase 4 requirements document.

---

# Stage A — Fix existing implementation and CI

## 3. Fix GitHub Actions failure

The reviewed GitHub Actions run failed at:

```bash
uv run ruff format --check .
```

Dependency installation and Ruff lint passed, but MyPy and Pytest were skipped.

First reproduce the failure and fix formatting.

Run:

```bash
uv sync --locked --dev --group sdk

uv run ruff format .
uv run ruff check .
uv run ruff format --check .
uv run mypy src

uv run --group sdk --with-requirements benchmarks/requirements.txt \
    pytest tests benchmarks/tests
```

Adapt commands to the repository's actual dependency configuration.

Fix all discovered:

- Formatting errors.
- Lint errors.
- Type-checking errors.
- Functional regressions.
- Incorrect assumptions in new Phase 4 tests.

Do not suppress errors or weaken tests merely to obtain a passing build.

Review the CI workflow and ensure relevant benchmark property tests are executed automatically where practical.

Record the final test count, failures, skipped tests and execution duration.

Verify that the final GitHub Actions run passes after the changes are committed and pushed. If remote execution cannot be verified, report that separately.

## 4. Review continuous routing correctness

Inspect:

```text
src/aegis/application/complexity.py
src/aegis/application/parallel_analysis.py
src/aegis/application/threshold_router.py
src/aegis/application/routing.py
src/aegis/adapters/tamarillo.py
src/aegis/adapters/switchyard_router.py
```

Ensure the new routing path receives Tamarillo's complete probability distribution.

The difficulty score must be:

\[
S=P(\text{Hard})+0.5P(\text{Moderate})
\]

Ensure that the legacy confidence cutoff does not unintentionally prevent the continuous router from using otherwise valid distributions.

Preserve separate handling of:

- Legacy strong-class probability.
- Continuous difficulty score.
- Maximum class probability.
- Probability margin.
- Normalized entropy.
- Missing or invalid predictions.

Do not interpret `1 - difficulty_score` as a downstream success probability.

Verify all threshold boundaries, moderate-region policies and fallback behaviour.

Ensure direct threshold routing cannot bypass:

- Privacy authorization.
- Model capability requirements.
- Context limits.
- Provider availability.
- Alias restrictions.
- Circuit breakers.

## 5. Fix and validate classifier input selection

Review the existing classification input selector.

Compare the implemented strategies:

- Full conversation.
- Latest user turn.
- Latest user turn with relevant context.
- Head-tail selection.

Inspect whether the latest-user strategy unnecessarily retains large system instructions or assistant outputs.

Keep necessary instructions and context-dependent references.

For ambiguous references such as "fix the previous code", preserve enough history to avoid classifying an incomplete task.

Do not assume that all old messages or RAG content are irrelevant.

Ensure classifier-only input selection never modifies:

- The original AIR request.
- Privacy inspection input.
- Prepared sanitized requests.
- Actual provider inference payloads.

## 6. Validate head-tail truncation

The implementation currently contains the following conservative behaviour:

```python
if truncated and not budget.trust_truncated:
    return None, True
```

Consequently, head-tail selection does not produce a usable classifier prediction unless truncated inputs are explicitly trusted.

Do not remove this safeguard blindly.

Evaluate both configurations:

```toml
trust_truncated = false
```

```toml
trust_truncated = true
```

Verify that:

- Actual ONNX input never exceeds 2,048 tokens.
- Required special tokens are preserved.
- Head and tail selection uses tokenizer IDs.
- Attention masks remain valid.
- Important middle instructions are not incorrectly assumed to be preserved.
- Truncated predictions are distinguishable in telemetry.

Evaluate the intended 25% head and 75% tail allocation, including special-token accounting.

Enable trusted truncation in the recommended configuration only if measured routing quality supports it.

## 7. Review long-context bypass

Inspect the existing long-context bypass implementation.

The proposed 4,000-token threshold must not be treated as universally correct.

The current implementation uses an approximate token count for bypass decisions. Evaluate its error against actual Tamarillo tokenizer counts on representative inputs.

Compare:

- No bypass.
- Conservative capable-tier bypass.
- Context-aware bypass.
- Conditional bypass.

Evaluate candidate thresholds such as:

```text
2048, 3000, 4000, 6000, 8000
```

Do not assume that long summarization, translation or extraction prompts require strong reasoning models.

Preserve independent context-window filtering.

Ensure the bypass occurs before ONNX execution and is recorded as a bypass rather than a successful classification.

Verify that skipped classification never skips privacy processing.

## 8. Review configuration defaults

The application currently retains Switchyard as its default routing strategy, while the example configuration uses lowest-cost routing.

The continuous threshold router is optional.

This is acceptable before validation, but the final documentation must clearly distinguish:

- Backward-compatible default configuration.
- Experimental configuration.
- Recommended configuration supported by Phase 4 evidence.

Do not silently enable every Phase 4 optimization.

Evaluate each feature and select defaults based on measured benefits and risks.

If evidence remains insufficient, retain conservative defaults.

---

# Stage B — Continuous complexity scoring validation

## 9. Establish baseline measurements

Reuse the existing complexity evaluation dataset:

- 132 historical calibration prompts.
- 385 historical held-out prompts.

Historical baseline:

| Metric | Baseline |
|---|---:|
| Classification accuracy | 63.90% |
| Macro F1 | 0.531 |
| Hard recall | 100% |
| Moderate recall | 0.71% |
| Easy recall | 100% |
| Easy prompts routed efficiently | 33.33% |
| Incorrect-efficient routing among moderate and hard prompts | 10% |

Reproduce the baseline using the pinned Tamarillo artifacts.

Where reproduction differs from historical measurements, investigate and document the reason.

Do not overwrite previous results.

## 10. Implement Phase 4 complexity benchmark runner

Create or extend a reproducible benchmark runner, for example:

```text
benchmarks/runners/phase4_complexity.py
```

Reuse existing evaluation utilities rather than duplicating infrastructure unnecessarily.

For every evaluated prompt, record:

- Dataset identifier.
- Expected complexity class.
- Strong probability.
- Moderate probability.
- Weak probability.
- Continuous difficulty score.
- Maximum probability.
- Probability margin.
- Normalized entropy.
- Token count.
- Input-selection strategy.
- Truncation status.
- Bypass status.
- Classification latency.
- Selected complexity region.
- Selected routing tier.

Use only synthetic or public benchmark prompts.

Do not expose real user prompts through benchmark artifacts.

Reuse stored classifier distributions when comparing threshold configurations so that grid search does not repeatedly execute ONNX inference.

## 11. Calibrate difficulty thresholds

Perform a grid search over:

\[
0\leq\tau_{\text{low}}<\tau_{\text{high}}\leq1
\]

Start with a reasonably fine search interval, such as 0.02 or 0.025.

Compare configurations using calibration data only.

Evaluate:

- Macro F1.
- Moderate-class recall.
- Easy-class recall.
- Hard-class recall.
- Incorrect-efficient routing.
- Easy-tier utilization.
- Abstention rate.

Use a constrained selection objective.

The initial objective should be to maximize efficient routing for easy tasks while keeping incorrect-efficient routing among moderate and hard prompts at or below the historical 10% baseline on comparable data.

Prefer lower hard-task under-routing.

Use macro F1 and moderate recall as additional selection criteria.

Lock thresholds before final evaluation.

Remember that if moderate and hard regions both select capable models, the upper threshold affects complexity classification but not binary tier selection.

## 12. Evaluate uncertainty handling

Compare:

1. Legacy confidence cutoff.
2. Hard probability without confidence cutoff.
3. Continuous difficulty without uncertainty gating.
4. Continuous difficulty with an entropy guard.
5. Continuous difficulty with a probability-margin guard.
6. Continuous difficulty with a hard-probability ceiling.
7. Combined uncertainty-aware routing.

Do not assume that additional guards improve routing.

Measure whether they prevent incorrect-efficient selections without unnecessarily escalating easy prompts.

Report classification coverage and routing quality separately.

## 13. Create a fresh complexity evaluation dataset

Historical held-out results have already influenced Phase 4 development. Therefore, they must not be treated as completely untouched final validation.

Create a fresh frozen evaluation dataset containing approximately 300 or more independently constructed and reviewed examples where feasible.

Include:

- Easy, moderate and hard English tasks.
- Short difficult prompts.
- Long simple prompts.
- Long reasoning prompts.
- Multi-turn context-dependent requests.
- Code explanation.
- Code debugging.
- Code generation.
- Mathematics.
- Information extraction.
- Summarization.
- Classification.
- Hindi.
- Gujarati.
- Mixed-language prompts.

Include examples where the decisive instruction appears in the middle of long content.

Use disjoint scenario families between calibration and final evaluation.

Document the labeling rubric and ambiguous cases.

Do not use Tamarillo predictions to generate expected labels.

If reliable multilingual annotations cannot be established, report those results as exploratory rather than authoritative.

Freeze the dataset and record checksums before final evaluation.

## 14. Routing ablation study

Run the following controlled experiments:

| ID | Configuration |
|---|---|
| R0 | Existing Tamarillo + Switchyard |
| R1 | Hard probability without confidence cutoff |
| R2 | Continuous difficulty thresholds |
| R3 | Continuous difficulty + uncertainty guards |
| R4 | Latest-user-turn classification |
| R5 | Latest user with relevant context |
| R6 | Trusted head-tail truncation |
| R7 | Long-context bypass |
| R8 | Unnecessary classifier-call skipping |
| R9 | Best-performing combined configuration |

Evaluate Switchyard and direct threshold routing on the same prompts.

Measure:

- Accuracy.
- Macro F1.
- Per-class precision and recall.
- Confusion matrices.
- Incorrect-efficient routing.
- Easy-tier utilization.
- Hard-task under-routing.
- Abstention and bypass rates.
- ONNX calls per request.
- P50, P95 and P99 classification latency.
- CPU utilization.

Break down results by category, language and input length.

If continuous scoring does not improve the existing baseline, report the negative result rather than forcing adoption.

---

# Stage C — Contextual privacy validation

## 15. Review contextual detection implementation

Inspect:

```text
src/aegis/adapters/contextual_detection.py
src/aegis/application/privacy.py
```

The current implementation examines bounded message boundaries and uses continuation indicators.

Validate its existing 160-character boundary configuration.

Evaluate whether different window sizes improve detection coverage without materially increasing false positives.

Do not expand contextual detection into unrestricted conversation concatenation.

Check:

- Cross-message email detection.
- Cross-message API credential detection.
- Split telephone numbers.
- Fragmented account identifiers.
- Unicode normalization.
- Intervening assistant messages.
- Explicit continuation indicators.
- Multiple unrelated entities.
- Overlapping detections.

Verify correct projection back into original message and content-block offsets.

Known sensitive fragments must not be forwarded because an entity spans multiple messages.

## 16. Create contextual privacy evaluation dataset

Create a frozen dataset with positive and negative examples.

Positive examples should include fragmented synthetic credentials, email addresses, identifiers and other supported structured values.

Negative examples should include unrelated conversation fragments, ordinary code, identifier-like strings and topic changes.

Include:

- The previously failing Phase 2 split-email fixture.
- Fresh variants of that fixture.
- Cross-role continuations.
- Multiple simultaneous sensitive entities.
- Misleading continuation patterns.

Do not use actual personal information or credentials.

Compare:

1. Existing Phase 3 privacy pipeline.
2. Phase 4 privacy pipeline without contextual detection.
3. Phase 4 privacy pipeline with contextual detection.

Measure:

- Character-level precision and recall.
- Exact-span precision and recall.
- Exact typed-span recall.
- Residual sensitive-fragment exposure.
- False-positive character coverage.
- Over-redaction.
- Detection latency.
- Additional ONNX calls.

Report both improvements and regressions.

Retain contextual detection as optional if its false-positive trade-off is not yet acceptable.

## 17. Validate universal sensitivity controls

Test:

```http
X-Aegis-Sensitivity: confidential
```

Across all four ingress protocols.

Verify:

- `normal`, `confidential` and `restricted` semantics.
- Body/header conflict resolution.
- Duplicate header rejection.
- Invalid value rejection.
- Deployment policy cannot be weakened.
- Restricted requests make zero upstream inference calls.
- Confidential requests cannot reach unauthorized destinations.
- Header values are never forwarded upstream.

Re-run existing prepared-request integrity, vault isolation and privacy authorization tests.

---

# Stage D — Token estimation and performance validation

## 18. Evaluate token estimation

Inspect:

```text
src/aegis/application/token_estimation.py
```

Compare:

- Original UTF-8 byte-based estimate.
- UTF-8 bytes divided by four.
- Configured local tokenizers where available.
- Conservative context-budget estimates.
- Expected output length heuristics.

Use existing Phase 2 provider-reported usage for matched requests.

Use new live usage only where permitted by the free-tier budget.

Measure:

- Mean absolute error.
- Median absolute error.
- Mean relative error.
- Systematic overestimation or underestimation.
- Context-budget underestimation rate.
- Provider cost-ranking disagreements.

Break down results across English, code, multilingual and structured inputs where suitable reference counts exist.

Never assume that one tokenizer matches every provider.

Keep the conservative context limit independent from expected cost estimation.

The estimated output length must never replace the actual enforced output-token maximum.

If provider-specific tokenizer evidence is unavailable, explicitly identify estimates as approximate.

## 19. Validate privacy detection caching

Inspect:

```text
src/aegis/application/analysis_cache.py
```

Benchmark repeated-history workloads of:

```text
5, 10, 20, 50 turns
```

Compare caching disabled and enabled.

Use both cold and warm cache runs.

Measure:

- Detector invocation count.
- ONNX invocation count.
- Cache hit rate.
- Cache miss rate.
- Eviction rate.
- Cache lookup overhead.
- End-to-end latency.
- CPU utilization.
-