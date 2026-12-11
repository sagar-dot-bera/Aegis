# Aegis — Phase 2: Live LLM Integration and Outcome-Based Validation

## 1. Project context

Aegis is a lightweight, self-hosted, privacy-aware AI inference gateway designed to protect sensitive information, intelligently route inference requests and reduce LLM inference expenditure while maintaining response quality.

The existing technology stack includes:

- Python and FastAPI.
- Modular monolith and hexagonal architecture.
- ONNX Runtime with CPU-only local inference.
- Horizon PII Redactor Small.
- Microsoft Presidio and deterministic recognizers.
- Tamarillo Prompt Complexity Router Tiny EN.
- NVIDIA NeMo Switchyard.
- OpenAI-compatible and Gemini provider adapters.
- Request-scoped entity vault.
- Streaming response reconstruction.
- SQLite audit logging.
- Docker.
- Pytest, Ruff and MyPy.

Phase 1 and Phase 1.5 have already been completed. They covered offline validation, privacy detection improvements, policy enforcement, mock provider integration, CPU profiling, concurrent inference and resource management.

Phase 2 must move beyond mock providers and synthetic complexity labels by evaluating Aegis against actual generative models.

## 2. Primary objectives

Phase 2 must answer the following questions:

1. Does Aegis function correctly with real generative models?
2. Can intelligent routing reduce estimated inference costs?
3. Does selecting cheaper models negatively affect response quality?
4. Is Tamarillo suitable for real-world model routing?
5. Does privacy processing negatively affect downstream response quality?
6. Can real LLMs reliably preserve reversible placeholders?
7. How much latency and computational overhead does Aegis introduce?
8. What architectural or machine learning improvements should be prioritized in Phase 3?

Prioritize experimental evidence over adding new features.

Do not assume that existing components are sufficiently accurate merely because their unit tests pass.

## 3. Review the repository

Before implementing anything, inspect the latest repository source code and documentation.

Pay particular attention to:

- `README.md`
- `doc/project_srs.md`
- `doc/AEGIS_IMPROVEMENT_PLAN.md`
- `doc/OFFLINE_VALIDATION_REPORT.md`
- `doc/PHASE_1_5_VALIDATION_REPORT.md`
- `doc/api.md`
- `doc/operations.md`
- `src/aegis/application/`
- `src/aegis/adapters/`
- `src/aegis/domain/`
- `benchmarks/`
- `scripts/`
- `tests/`

Understand existing validation utilities, architectural boundaries, benchmark methodologies and known limitations.

Reuse existing infrastructure wherever possible.

Do not repeat experiments already completed in Phase 1 or Phase 1.5 unless regression validation is necessary.

Record the starting Git commit to make comparisons reproducible.

## 4. Gemini API configuration and free-tier restrictions

I will provide the following environment variable in the project's existing `.env` file:

```env
GEMINI_API_KEY=your_api_key
```

Use the existing Gemini provider adapter.

### Mandatory restrictions

- Total monetary budget: $0.
- Use Gemini API free-tier models exclusively.
- Never enable billing.
- Never use a paid API or paid-only model.
- Never print, log, commit or expose API keys.
- Do not overwrite my existing `.env` configuration.
- Do not send real personal information, credentials or confidential documents to Gemini.
- Do not attempt to bypass provider quotas.
- Do not rotate multiple accounts or API keys to evade restrictions.
- Do not introduce any additional paid service.

Gemini free-tier requests may be subject to different data-use conditions from paid requests. Therefore, all externally transmitted benchmark information must be public or fictional.

### Model selection

Select two available free-tier Gemini models:

- Efficient model: preferably a Flash-Lite class model.
- Capable model: preferably a stronger Flash or Pro class model, provided it is available on the free tier.

Do not hardcode potentially outdated model identifiers.

Discover available models using current Google documentation and the Gemini model-listing endpoint where appropriate.

Model availability alone does not establish free-tier eligibility. Verify both access and applicable pricing before making generation requests.

Record:

- Exact model identifier.
- Model version, where available.
- Free-tier eligibility.
- Supported inference features.
- Applicable request and token quotas, where available.
- Published paid-tier input and output token prices.
- Pricing source and verification date.

Make both model identifiers configurable.

If only one suitable free model is available, complete provider integration, privacy and performance validation using that model. Clearly report that comparative routing evaluation could not be completed.

Do not silently substitute models during an experiment.

## 5. API request budget

The initial Phase 2 pilot must make no more than 160 external generation API attempts, including failed attempts and retries.

Suggested allocation:

| Experiment | Maximum initial attempts |
|---|---:|
| Live provider smoke tests | 10 |
| 40 routing prompts across two models | 80 |
| 10 privacy tasks across three input variants | 30 |
| End-to-end gateway validation | 20 |
| Response consistency testing | 20 |
| Total | 160 |

These are maximum allocations, not an obligation to consume the entire budget.

Reduce the sample size if the available free-tier quota requires it.

Implement a centralized request budget manager shared across all live benchmark runners.

Requirements:

- Count every outbound generation attempt.
- Count retries and failed requests.
- Persist request counts across process restarts.
- Support configurable per-run limits.
- Support configurable daily limits.
- Respect request-per-minute and token-per-minute limits.
- Begin with sequential requests.
- Respect provider retry instructions.
- Stop cleanly when quota is exhausted.
- Prevent unlimited retries.
- Do not repeatedly retry daily quota failures.
- Resume from saved checkpoints without repeating completed requests.

Before executing live experiments, provide a dry-run summary showing:

- Selected models.
- Dataset size.
- Planned API attempts.
- Maximum retry allowance.
- Estimated token consumption.
- Free-tier constraints.
- Experiment configuration.

If free-tier eligibility cannot be verified, do not execute live generation requests.

## 6. Phase 2.1 — Real Gemini provider integration

Validate Aegis against real Gemini inference using its existing provider adapter.

Test the complete gateway rather than only calling the Gemini SDK directly.

### Validate the following

- Gateway authentication.
- Buffered inference.
- Streaming inference.
- Provider authentication.
- Explicit model selection.
- Automatic model selection.
- Multi-turn conversations.
- System messages.
- Provider-reported token consumption.
- Response parsing.
- Streaming termination.
- Placeholder reconstruction.
- Request timeout handling.
- Client cancellation.

Use existing mock provider infrastructure for controlled reliability scenarios, including:

- HTTP 429 responses.
- HTTP 500 responses.
- Connection failures.
- Invalid response structures.
- Retry exhaustion.
- Circuit breaker opening and recovery.
- Provider fallback.
- Interrupted streaming responses.

Do not deliberately exhaust Gemini quotas to test error handling.

### Privacy invariants

Inspect outbound payloads at the provider adapter boundary using test instrumentation.

Verify that:

- Blocked requests result in zero outbound provider calls.
- Unauthorized destinations never receive requests.
- Redacted information is absent from outgoing payloads.
- Tokenized information is replaced with request-scoped placeholders.
- Retries reuse the approved prepared payload.
- Privacy policies cannot be bypassed by routing or fallback.
- Streaming does not retry after partial output has been emitted.
- Sensitive information does not appear in logs, metrics, audit records or errors.

Keep provider transport tests separate from detector accuracy tests.

A successful policy test does not establish that every sensitive entity will be detected.

## 7. Phase 2.2 — Generation limits and usage accounting

The current gateway estimates output length when making routing decisions but does not enforce a corresponding provider generation limit.

Review:

- `src/aegis/application/routing.py`
- `src/aegis/domain/contracts.py`
- `src/aegis/adapters/http.py`
- `src/aegis/adapters/openai_provider.py`
- `src/aegis/adapters/gemini_provider.py`

Address this issue before conducting large-scale comparisons.

Implement:

- Configurable maximum output tokens.
- Request-level generation limits where appropriate.
- Provider-specific translation of generation limits.
- Correct handling of length-limited responses.
- Consistent generation limits across baseline models.
- Accurate recording of provider-reported usage.
- Explicit reporting of missing usage.
- Accounting for retried or unsuccessful attempts where usage is available.

If supported by the selected models, control generation settings such as temperature consistently.

Record any differences in provider-specific reasoning or thinking-token behaviour. Do not assume the same output token limit necessarily produces equivalent reasoning budgets across models.

Do not treat valid length-limited responses as generic provider failures.

Do not treat missing usage as zero cost.

Preserve existing API compatibility wherever practical.

Add regression tests for all changes.

## 8. Phase 2.3 — Build the routing evaluation dataset

Create an initial pilot dataset containing 40 representative prompts.

### Suggested distribution

| Category | Initial samples |
|---|---:|
| Text classification | 5 |
| Information extraction | 5 |
| Summarization | 5 |
| Question answering | 5 |
| Mathematical reasoning | 5 |
| Coding and debugging | 5 |
| Instruction following | 5 |
| Multi-turn tasks | 5 |
| Total | 40 |

Include simple, moderate and difficult tasks.

Include variations in prompt length, expected response length, ambiguity and reasoning requirements.

Prefer established public evaluation datasets where appropriate. Synthetic examples are acceptable for supplementing missing categories.

Potential sources include:

- GSM8K for mathematical reasoning.
- HumanEval or MBPP for code generation.
- Public classification datasets.
- Public question-answering datasets.
- Public information extraction datasets.
- Independently authored instruction-following tasks.

Check dataset licenses before including or redistributing data.

Do not rely entirely on LLM-generated benchmarks.

### Dataset schema

Each example should contain:

```json
{
  "task_id": "math_001",
  "category": "mathematical_reasoning",
  "messages": [
    {
      "role": "user",
      "content": "Example evaluation prompt"
    }
  ],
  "expected_answer": "Expected result",
  "grading_method": "exact_match",
  "source": "dataset_name",
  "split": "test"
}
```

Adapt the schema to existing repository conventions.

### Dataset requirements

- Unique task identifiers.
- Reproducible sampling.
- Documented source and provenance.
- Explicit grading criteria.
- Dataset checksums.
- Calibration, validation and held-out test splits.
- No overlapping or near-duplicate tasks across splits.
- No changes to labels after inspecting results.

The 40-prompt dataset is a pilot, not a statistically robust final benchmark.

Because the pilot is small, clearly report uncertainty and avoid overinterpreting per-category results or calibrated thresholds.

Design the benchmark so it can later expand to 100, 200 and 400 prompts without restructuring the evaluation framework.

## 9. Phase 2.4 — Evaluate downstream model capabilities

Execute every routing benchmark prompt against both selected Gemini models.

This requires approximately 80 generation requests for the initial 40-prompt dataset.

Use fixed model selection during these experiments. Do not allow Tamarillo or Switchyard to influence the baseline model choice.

Both models should receive identical privacy-approved input messages and comparable generation settings.

### Record the following

- Task ID.
- Model identifier.
- Task category.
- Generated response.
- Response correctness.
- Task-specific quality score.
- Pass or fail.
- Input token usage.
- Output token usage.
- Additional token categories where reported.
- Estimated production cost.
- Total response latency.
- Time to first token for streaming requests.
- Number of provider attempts.
- Finish reason.
- Provider errors.
- Truncation status.

### Evaluation methodology

Prefer deterministic grading to avoid spending free-tier quota on LLM judges.

Use:

- Exact match for classification.
- Field-level precision, recall and F1 for extraction.
- Numeric or symbolic correctness for mathematics.
- Unit tests for coding.
- JSON schema validation for structured responses.
- Explicit constraints for instruction-following tasks.
- Reference-based metrics and documented rubrics for summarization.

Do not evaluate arbitrary generated code directly on the host.

Run generated code inside an isolated environment with:

- No API keys or secrets.
- No network access.
- CPU and memory limits.
- Execution timeouts.
- Restricted filesystem access.

If safe code execution is unavailable, do not execute generated code. Report that limitation.

For subjective tasks, use transparent rubrics and retain outputs for manual review.

Do not use Tamarillo's complexity prediction as the ground truth for whether a model can solve a task.

Ground truth must come from downstream outcomes.

### Example result record

```json
{
  "task_id": "math_001",
  "category": "mathematical_reasoning",
  "split": "test",
  "model": "configured_model_identifier",
  "quality_score": 1.0,
  "passed": true,
  "input_tokens": 120,
  "output_tokens": 180,
  "estimated_cost_usd": 0.00012,
  "actual_expenditure_usd": 0,
  "latency_ms": 850,
  "attempts": 1,
  "finish_reason": "stop"
}
```

These values are illustrative. Never include them as measured experimental results.

## 10. Phase 2.5 — Evaluate intelligent routing

Compare five routing strategies using the recorded downstream model outcomes.

### Strategy A — Always capable

Every eligible request is assigned to the capable model.

This is the primary quality baseline.

### Strategy B — Always efficient

Every eligible request is assigned to the efficient model.

This establishes the inexpensive baseline.

### Strategy C — Current Aegis router

Use the existing Tamarillo and Switchyard integration with its current default configuration.

Evaluate the current implementation before making changes.

### Strategy D — Lowest-cost routing

Use the existing deterministic cost-based routing strategy.

If it produces identical decisions to always-efficient routing, report that result rather than treating it as a distinct improvement.

### Strategy E — Retrospective oracle

For every task, select the cheapest eligible model whose observed response satisfies the predefined quality requirement.

If neither model succeeds, record the task as unsolved.

The oracle is a retrospective reference, not a deployable algorithm.

### Important optimization

Do not make another external generation request for every routing strategy.

Reuse the responses already collected in Phase 2.4.

For each task:

1. Run local privacy processing.
2. Run Tamarillo classification.
3. Execute the Switchyard routing decision.
4. Determine the selected model.
5. Retrieve that model's recorded response and evaluation result.
6. Calculate simulated routing quality and estimated cost.

This allows multiple routing strategies and thousands of threshold configurations to be evaluated without consuming additional Gemini generation quota.

Clearly distinguish offline replay-based routing evaluation from actual end-to-end live gateway measurements.

Execute a representative subset through the actual gateway to validate integration.

### Metrics

Calculate:

- Task success rate.
- Mean response quality.
- Quality difference relative to always capable.
- Estimated total inference cost.
- Cost per successful task.
- Estimated cost savings.
- Efficient-model utilization.
- Capable-model utilization.
- Incorrect efficient routing rate.
- Unnecessary capable routing rate.
- Classifier abstention rate.
- Fallback rate.
- Per-category performance.

Define incorrect efficient routing as selecting an efficient model that fails when an eligible capable model succeeds.

Define unnecessary capable routing as selecting a capable model when an eligible cheaper model also meets the quality requirement.

Report the denominator for every rate.

Report separately:

- Both models succeed.
- Only the efficient model succeeds.
- Only the capable model succeeds.
- Neither model succeeds.

## 11. Phase 2.6 — Estimated inference cost analysis

All actual inference expenditure during Phase 2 must remain zero.

However, evaluate hypothetical production costs using actual token usage and published paid-tier Gemini prices.

Calculate estimated cost as:

```text
Estimated inference cost =
    (Input tokens × Input price per million tokens
    + Output tokens × Output price per million tokens)
    / 1,000,000
```

Account for additional billable token categories, context-dependent prices or other relevant pricing conditions when applicable.

Calculate estimated savings as:

```text
Estimated savings percentage =
    (Baseline estimated cost - Aegis estimated cost)
    / Baseline estimated cost × 100
```

Also calculate:

```text
Cost per successful task =
    Total estimated cost / Number of successful tasks
```

Report undefined ratios when denominators are zero.

Requirements:

- Use current official Gemini pricing documentation.
- Record pricing verification dates.
- Record exact model identifiers.
- Use consistent currency and pricing assumptions.
- Distinguish free-tier expenditure from hypothetical paid-tier charges.
- Include retry costs where known.
- Report missing usage and incomplete cost records.
- Report the proportion of results included in cost calculations.

Do not claim that Aegis has saved actual money during free-tier experiments.

Do not present hypothetical provider savings as net savings after local CPU, memory and operational costs unless those costs have also been evaluated.

## 12. Phase 2.7 — Outcome-based Tamarillo calibration

The Phase 1 evaluation identified significant limitations in Tamarillo's moderate-complexity classification.

Reported results included:

- Overall classification accuracy of 63.90%.
- Moderate-class recall of approximately 0.71%.
- Conservative fallback on uncertain and oversized prompts.
- No verified relationship between classifier scores and actual downstream model success.

Use the real downstream evaluation results to investigate these limitations.

### Collect classifier information

For every routing evaluation prompt, record:

- Strong-model score.
- Moderate-model score.
- Weak-model score.
- Maximum classifier confidence.
- Selected model tier.
- Selected model identifier.
- Routing reason.
- Abstention status.
- Classifier latency.
- Actual efficient-model outcome.
- Actual capable-model outcome.

### Evaluate threshold configurations

Evaluate a configurable grid of:

- `routing_strong_threshold`
- `classifier_min_confidence`

For example:

```python
strong_thresholds = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]

confidence_thresholds = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
```

Reuse recorded classifier outputs and downstream outcomes.

Do not consume additional Gemini quota for threshold comparisons.

### Calibration rules

- Select candidate thresholds using calibration data.
- Validate selection using validation data.
- Evaluate the selected configuration on held-out test data.
- Do not optimize thresholds against the test set.
- Preserve the current default configuration as a baseline.
- Prioritize response quality over cost savings.
- Measure incorrect efficient selections separately.

Investigate whether Tamarillo's scores correlate with:

- Efficient-model success.
- Capable-model success.
- The relative advantage of the capable model.
- Task category.
- Prompt length.
- Actual generation cost.

Do not interpret `1 - strong_score` as a calibrated provider-specific probability of success.

Generate a quality-cost tradeoff curve.

If the initial dataset is too small to establish reliable calibration, treat results as exploratory.

Do not change application defaults based solely on the 40-prompt pilot.

Do not train, fine-tune or replace Tamarillo during Phase 2.

The purpose of this experiment is to determine whether calibration is sufficient or whether Phase 3 should introduce a new routing model.

## 13. Phase 2.8 — Privacy impact on downstream response quality

Create a dedicated initial benchmark containing 10 privacy-sensitive tasks using exclusively fabricated information.

Include cases involving:

- Fictional names.
- Fictional email addresses.
- Fictional phone numbers.
- Fictional addresses.
- Published payment-card test numbers.
- Fabricated credentials.
- Configured confidential phrases.
- Repeated entities.
- Structured information extraction.
- Multi-turn conversations.
- Cross-message sensitive information.

Include both straightforward and difficult privacy cases.

For each task, compare three external inference variants and four evaluation stages.

### Variant A — Original fictional input

Send the original fictional prompt directly to the selected Gemini model.

This establishes the downstream quality baseline.

Never use real sensitive information.

### Variant B — Redacted input

Apply Aegis's permanent redaction policy before inference.

Measure whether redaction removes information necessary for completing the task.

### Variant C — Tokenized input

Replace detected sensitive values with request-scoped reversible placeholders.

Evaluate whether the model preserves and correctly uses the placeholders.

### Stage D — Tokenized input with reconstruction

Reuse the output from Variant C and evaluate the response after Aegis restores valid placeholders.

Do not make another external inference request for Stage D.

This experiment requires approximately 30 external generation attempts for 10 tasks.

### Privacy metrics

Measure:

- Character-level detection recall.
- Exact entity detection recall.
- Entity-type correctness.
- Request-level residual leakage.
- Outbound sensitive information exposure.
- Over-redaction.
- Policy enforcement violations.
- Placeholder preservation rate.
- Placeholder reconstruction accuracy.
- Unresolved placeholders.
- Incorrect placeholder reconstruction.
- Cross-request reconstruction violations.

Report security-relevant failures individually rather than hiding them inside aggregate scores.

### Response-quality metrics

Measure:

- Original response quality.
- Redacted response quality.
- Tokenized response quality.
- Reconstructed response quality.
- Task success degradation.
- Output-format preservation.
- Input token overhead.
- Output token overhead.
- Additional estimated production cost.
- Additional local processing latency.

### Special cases

Test how Gemini handles placeholders during:

- Summarization.
- Information extraction.
- Text transformations.
- Repeated entity references.
- Structured JSON responses.
- Streaming responses.
- Multi-turn conversations.

Test the known cross-message detection limitation identified in Phase 1.5.

Do not fix detector weaknesses by weakening privacy rules or blindly concatenating unrelated messages.

Record these findings for Phase 3.

Do not claim production-grade privacy protection based on a small synthetic dataset.

## 14. Phase 2.9 — End-to-end latency evaluation

Compare real Gemini inference latency through Aegis against direct provider inference.

Use identical model identifiers, prompts and generation settings for matched comparisons.

Where existing experiments provide suitable measurements, reuse them.

Use the reserved end-to-end validation budget for additional matched measurements.

### Measure gateway components separately

- HTTP request parsing.
- Authentication and validation.
- Admission queue wait.
- Privacy detection.
- Policy evaluation.
- Sanitization.
- Horizon ONNX execution.
- Tamarillo ONNX execution.
- Native executor queue wait.
- Switchyard routing.
- Provider execution.
- Response reconstruction.
- Total gateway latency.

For streaming requests, also measure:

- Time to first token.
- Time to first user-visible content.
- Streaming completion time.

### Performance metrics

Report:

- P50 latency.
- P95 latency.
- P99 latency, only with appropriate sample-size caveats.
- Mean latency.
- CPU utilization.
- Memory utilization.
- Request success rate.
- Failure rate.
- Throughput.
- Additional gateway overhead.

Because privacy and complexity analysis execute concurrently, do not add overlapping durations as if they were sequential.

Use monotonic clocks for duration measurement.

Separate:

- Cold startup.
- First inference.
- Warm inference.
- Short prompts.
- Medium prompts.
- Long prompts.
- Multi-turn histories.

Use modest live concurrency within free-tier quotas.

Do not perform high-concurrency stress testing against Gemini.

Use the existing deterministic mock provider for:

- Sustained high-concurrency testing.
- Queue saturation.
- Backpressure.
- Overload recovery.
- Long-duration testing.
- Worker pool comparisons.

Compare two and four shared analysis workers with one ONNX thread per model where further measurement is useful.

Do not change production defaults based only on a single hardware configuration.

## 15. Phase 2.10 — Response consistency

Use a representative subset of benchmark tasks to evaluate response variability.

Use the remaining response consistency budget, up to 20 external generation attempts.

Repeat selected prompts under identical generation configurations.

Measure:

- Variation in task correctness.
- Variation in quality scores.
- Variation in output token consumption.
- Variation in latency.
- Variation in placeholder preservation.
- Changes in output structure.

Use repeated outcomes to determine whether a single response per model provides sufficient evidence for routing evaluation.

Do not assume deterministic behaviour merely because temperature is configured to zero.

If the response consistency budget is unavailable, report that the primary benchmark uses single observed outcomes.

## 16. Experiment infrastructure

Extend the existing `benchmarks/` directory.

Do not create an unrelated benchmarking framework.

Suggested structure:

```text
benchmarks/
├── configs/
│   └── phase2.example.toml
├── datasets/
│   ├── outcomes/
│   │   ├── prepare.py
│   │   └── pilot.json
│   └── privacy/
│       └── phase2_quality.json
├── runners/
│   ├── live_provider_eval.py
│   ├── outcome_eval.py
│   ├── routing_policy_eval.py
│   ├── routing_calibration.py
│   ├── privacy_quality_eval.py
│   ├── live_latency_eval.py
│   └── request_budget.py
├── results/
│   └── phase2/
└── tests/
```

Adapt filenames to existing repository conventions.

### Required capabilities

- Configurable model identifiers.
- Configurable request budgets.
- Configurable rate limits.
- Configurable generation settings.
- Configurable dataset sizes.
- Deterministic sampling.
- Dataset checksums.
- Experiment identifiers.
- Structured JSON or JSONL results.
- CSV summaries.
- Incremental result persistence.
- Resumable experiments.
- Duplicate request prevention.
- Rate-limit-aware scheduling.
- Limited retries with exponential backoff and jitter.
- Safe error handling.
- Sanitized logging.
- Dry-run mode.
- Reproducible experiment metadata.

Persist successful responses immediately.

Do not require completed requests to be repeated after quota exhaustion or process termination.

Use a stable result identifier derived from relevant experiment parameters, including:

- Task ID.
- Dataset version.
- Model identifier.
- Generation configuration.
- Privacy variant.
- Experiment version.

Ensure incomplete or ambiguous attempts are not silently treated as successful results.

Do not introduce response caching into the production gateway.

Benchmark response persistence is separate from gateway response caching.

### Example experiment configuration

```toml
[experiment]
name = "phase2-free-tier-pilot"
monetary_budget_usd = 0
max_generation_attempts = 160
routing_samples = 40
privacy_samples = 10
concurrency = 1
resume = true
free_tier_only = true

[models]
efficient = "CONFIGURE_AVAILABLE_FREE_MODEL"
capable = "CONFIGURE_AVAILABLE_FREE_MODEL"

[generation]
max_output_tokens = 512
temperature = 0.0

[retries]
max_attempts = 2
```

The configuration above is illustrative.

Adapt output limits to task requirements where necessary, but keep them identical across compared models for the same task.

Do not hardcode unverified free-tier quota values.

## 17. Required visualizations

Generate charts using measured results.

Include:

1. Estimated production cost by routing strategy.
2. Task success rate by routing strategy.
3. Quality-cost Pareto frontier.
4. Cost per successful task.
5. Efficient versus capable model success by task category.
6. Incorrect efficient routing by task category.
7. Tamarillo threshold calibration.
8. Classifier score versus downstream model success.
9. Privacy processing impact on response quality.
10. Placeholder preservation and reconstruction.
11. Residual sensitive information exposure.
12. Token overhead introduced by privacy processing.
13. Direct provider versus gateway latency.
14. Gateway latency breakdown.
15. Response consistency.

Charts must contain:

- Clear titles.
- Correct units.
- Sample sizes.
- Relevant legends.
- Descriptions of what is measured.
- Appropriate uncertainty information where possible.

Do not generate meaningless charts for experiments with insufficient observations.

Do not generate fictional results to fill missing charts.

## 18. Proposed acceptance criteria

Treat these as preliminary engineering targets, not guaranteed outcomes.

| Metric | Target |
|---|---|
| Actual API expenditure | $0 |
| External generation attempts | At most 160 in the initial pilot |
| Unauthorized outbound requests | Zero in tested cases |
| Outbound calls for blocked requests | Zero |
| Cross-request placeholder restoration | Zero in tested cases |
| Estimated production cost reduction | At least 20% relative to always capable |
| Task success degradation | No more than 2 percentage points |
| Incorrect efficient routing | Below 5% |
| Exact placeholder reconstruction | At least 99% on applicable cases |
| Additional gateway P95 latency | Below 150 ms for short, low-concurrency requests |
| Existing regression tests | All passing |

The initial pilot is too small to establish strong statistical guarantees for several of these targets.

Report observed counts and uncertainty alongside percentages.

Classify every acceptance criterion as:

- Achieved in the observed sample.
- Not achieved.
- Insufficient evidence.
- Not evaluated.

Do not manipulate datasets, grading rules, threshold selection or sample selection to satisfy targets.

A failed experiment is an acceptable and useful outcome.

## 19. Testing and code quality

Add regression tests covering all implementation changes.

Run:

```bash
uv run ruff check .
uv run ruff format --check .
uv run mypy src
uv run pytest
```

Ensure:

- Existing tests remain passing.
- Live Gemini tests are explicitly opt-in.
- CI does not require API keys.
- CI does not make external generation requests.
- Request budget enforcement is tested.
- Quota exhaustion is tested using mocks.
- Experiment resumption is tested.
- Duplicate request prevention is tested.
- Missing usage handling is tested.
- Cost calculation is tested.
- Dataset integrity validation is tested.
- Threshold calibration does not access held-out labels.

Preserve all Phase 1 and Phase 1.5 benchmark results.

Do not delete or overwrite historical validation artifacts.

## 20. Execution order

Execute Phase 2 in the following order:

1. Review the repository and previous validation reports.
2. Record the starting commit and environment.
3. Verify `.env` configuration without exposing secrets.
4. Discover available free-tier Gemini models.
5. Verify free-tier eligibility and pricing assumptions.
6. Implement the request budget and checkpointing infrastructure.
7. Address generation limits and usage accounting.
8. Run local regression tests.
9. Perform a small live provider smoke test.
10. Prepare and freeze the initial routing and privacy datasets.
11. Produce a dry-run experiment summary.
12. Execute the routing model outcome benchmark.
13. Evaluate all routing strategies using recorded outcomes.
14. Perform exploratory Tamarillo threshold calibration.
15. Execute privacy-quality experiments.
16. Perform representative end-to-end gateway measurements.
17. Perform response consistency testing where quota permits.
18. Generate charts and summaries.
19. Run final regression tests.
20. Write the Phase 2 validation report.

Do not stop after merely implementing benchmark scripts if live execution is possible within the verified free-tier limits.

If quota is exhausted, save all results and provide explicit resume commands.

Do not automatically schedule future execution or attempt to bypass exhausted quotas.

## 21. Final deliverables

Create the following primary report:

```text
doc/PHASE_2_VALIDATION_REPORT.md
```

The report must include:

### Executive summary

- What was implemented.
- What experiments were executed.
- Key findings.
- Major limitations.
- Whether Aegis's core objectives were supported by the collected evidence.

### Experimental environment

- Git commit.
- Python version.
- Operating system.
- CPU configuration.
- Available memory.
- ONNX Runtime version.
- Gateway configuration.
- Model identifiers.
- Pricing assumptions.
- Free-tier quota constraints.

### Implementation changes

- Modified files.
- New functionality.
- Bug fixes.
- Regression tests.
- Architectural decisions.

### Model evaluation

- Dataset provenance.
- Grading methodology.
- Dataset splits.
- Efficient model performance.
- Capable model performance.
- Response consistency.
- Known evaluation limitations.

### Routing evaluation

- Strategy comparisons.
- Estimated cost savings.
- Response quality differences.
- Incorrect efficient routing.
- Unnecessary capable routing.
- Threshold experiments.
- Tamarillo suitability.

### Privacy evaluation

- Detection performance.
- Outbound leakage.
- Policy enforcement.
- Placeholder preservation.
- Reconstruction accuracy.
- Response-quality degradation.
- Known privacy weaknesses.

### Performance evaluation

- Direct provider latency.
- Gateway latency.
- Local processing overhead.
- CPU and memory measurements.
- Streaming performance.
- Concurrency limitations.

### Request and cost accounting

- Total generation attempts.
- Successful attempts.
- Failed attempts.
- Retried attempts.
- Quota exhaustion events.
- Missing usage records.
- Actual monetary expenditure.
- Hypothetical production cost.

### Final conclusions

- Acceptance criteria results.
- Failed experiments.
- Incomplete experiments.
- Statistical limitations.
- Reproduction instructions.
- Resume instructions.
- Recommended Phase 3 development plan.

Also deliver:

- Raw structured results.
- Benchmark datasets.
- Dataset provenance documentation.
- Evaluation scripts.
- Generated charts.
- Test results.
- Example experiment configuration.
- Reproduction commands.

## 22. Phase 3 recommendations

Based on actual Phase 2 findings, recommend which improvements should be prioritized next.

Investigate whether the evidence supports:

- Retaining Tamarillo unchanged.
- Calibrating Tamarillo.
- Training a lightweight model-specific routing classifier.
- Using logistic regression or LightGBM for downstream success prediction.
- Introducing provider-specific capability estimation.
- Improving context-aware privacy detection.
- Improving cross-message entity recognition.
- Adding secure local detection caching.
- Improving token estimation.
- Implementing workload-aware admission control.
- Improving placeholder design.
- Expanding provider support.

Do not implement these larger changes during Phase 2 unless they are necessary to correct a defect that prevents valid evaluation.

Each recommendation must reference the experimental findings that justify it.

## 23. Restrictions

Do not:

- Spend money.
- Enable billing.
- Use paid-only models.
- Exceed configured request budgets.
- Bypass provider rate limits.
- Rewrite the existing architecture unnecessarily.
- Replace Horizon, Tamarillo or Switchyard without evidence.
- Train or fine-tune models during Phase 2.
- Introduce Redis, Kubernetes or unnecessary microservices.
- Add an external LLM to the privacy detection pipeline.
- Send real sensitive information to Gemini.
- Expose API keys.
- Execute untrusted generated code on the host.
- Fabricate measurements.
- Modify benchmark labels after scoring.
- Tune thresholds using held-out test data.
- Claim actual monetary savings from free-tier experiments.
- Claim statistically robust results from an insufficient sample.
- Claim production-grade privacy guarantees.

## 24. Final instructions

The objective of Phase 2 is not to make Aegis appear successful.

The objective is to discover whether its existing architecture and machine learning components actually work against real downstream models.

If Tamarillo performs poorly, report it.

If privacy tokenization reduces response quality, report it.

If privacy detection misses sensitive information, report it.

If the routing strategy provides little cost benefit, report it.

If Gemini free-tier restrictions prevent the full experiment, report exactly what was completed and what remains.

Prioritize correctness, rigorous experimentation, reproducibility and transparent reporting.

Preserve the current architecture and use the results to guide Phase 3.

Begin by reviewing the repository, verifying free-tier model availability and implementing the budget-controlled evaluation infrastructure. Then execute all feasible Phase 2 experiments within the zero-dollar budget.
