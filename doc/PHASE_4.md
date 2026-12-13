# Aegis — Phase 4: Routing Intelligence, Privacy Optimization, Performance and Final Validation

## 1. Project context

Aegis is a lightweight, self-hosted, privacy-aware, provider-agnostic LLM inference gateway.

Its primary objectives are:

- Prevent sensitive information from being unnecessarily transmitted to external inference providers.
- Reduce inference expenditure through intelligent model routing.
- Maintain acceptable downstream response quality.
- Support multiple client SDKs and inference provider protocols.
- Minimize local computational overhead.
- Remain lightweight enough to operate on ordinary CPU-based machines.

The existing implementation includes:

- Python and FastAPI.
- Hexagonal architecture and modular monolith design.
- Horizon PII Redactor Small.
- Microsoft Presidio and deterministic recognizers.
- Tamarillo Prompt Complexity Router Tiny EN.
- NVIDIA NeMo Switchyard.
- CPU-only ONNX Runtime.
- Aegis Intermediate Representation (AIR v1).
- OpenAI, Anthropic, Gemini and canonical inbound APIs.
- Native and OpenAI-compatible outbound adapters.
- Capability-aware routing.
- Signed prepared requests.
- Request-scoped entity vaults.
- Streaming placeholder reconstruction.
- Typed provider extensions.
- TOML-based configuration.
- Bounded executors, retries and circuit breakers.

Phase 3 successfully introduced universal protocol translation and provider independence.

Phase 4 must improve the existing system rather than substantially expand its feature set.

Aegis is intended to be a technically rigorous portfolio project. Prioritize measurable improvements, reproducibility, clean architecture and defensible engineering decisions over enterprise-scale features.

---

## 2. Existing problems and experimental evidence

The previous validation reports identified the following weaknesses.

### Complexity classification

| Metric | Existing reported result |
|---|---:|
| Three-class accuracy | 63.90% |
| Macro F1 | 0.531 |
| Hard-class recall | 100% |
| Moderate-class recall | 0.71% |
| Easy-class recall | 100% |
| Easy prompts routed efficiently | 33.33% |
| Incorrect-efficient routing among moderate and hard prompts | 10% |
| Phase 2 classifier abstention | 50% |
| Phase 2 capable-tier selections | 39/40 |
| Tamarillo context limit | 2,048 tokens |

The existing held-out confusion matrix is:

| Actual class | Predicted hard | Moderate | Easy | Oversized |
|---|---:|---:|---:|---:|
| Hard | 140 | 0 | 0 | 0 |
| Moderate | 69 | 1 | 60 | 10 |
| Easy | 0 | 0 | 105 | 0 |

These results suggest that Tamarillo distinguishes the two extremes on the existing synthetic English dataset but struggles with moderate complexity.

The routing policy also appears excessively conservative.

### Privacy detection

- Sensitive information split across separate messages can evade detection.
- The Phase 2 split-email fixture detected only 7 of 23 annotated sensitive characters.
- Per-request sensitivity controls are inconsistent across inbound protocols.
- Previously processed conversation messages undergo repeated privacy inference.

### Cost estimation

- Input token estimation relies on UTF-8 byte length.
- Maximum output tokens are used as a proxy for expected generated tokens.
- Provider-specific tokenization and billing differences are not sufficiently represented.

### Performance

- Long classification inputs introduce significant CPU inference overhead.
- Authenticated requests can be buffered before execution admission.
- Buffered upstream responses lack explicit response-size limits.
- Sustained mixed-protocol workload performance requires further validation.

### Live evaluation

- Phase 2 stopped after an upstream HTTP 429.
- Only seven comparable downstream model pairs were completed.
- The existing routing policy demonstrated 0% estimated savings against always-capable routing on the completed common-cost subset.
- Always-efficient routing would have reduced hypothetical cost by approximately 96.3% on that small subset without observed success loss.
- Native Phase 3 adapters have not been validated against live providers.

Do not generalize the small Phase 2 sample to arbitrary workloads.

---

## 3. Global implementation constraints

Phase 4 must obey the following constraints:

1. Do not train or fine-tune a new ML model.
2. Retain Tamarillo as the primary complexity classifier.
3. Retain Horizon, Presidio and deterministic privacy recognizers.
4. Retain CPU-only local inference.
5. Preserve AIR v1 and the Phase 3 protocol architecture.
6. Preserve all existing security boundaries.
7. Do not require paid inference APIs.
8. Do not introduce Redis, Kubernetes, microservices or distributed infrastructure.
9. Do not introduce another pretrained classifier unless explicitly approved after the proposed experiments fail.
10. Do not implement dashboards, multimodal inference or tool calling.
11. Do not silently change production routing defaults without evaluation evidence.
12. Do not weaken privacy enforcement to improve latency.
13. Do not fabricate experimental results.
14. Preserve existing public API and configuration compatibility wherever practical.

The total external inference expenditure must remain $0.

---

# Phase 4.0 — Repository review and baseline establishment

## 4. Inspect the current implementation

Review the latest repository rather than assuming that all paths and implementations remain unchanged.

Inspect:

- `README.md`
- `doc/OFFLINE_VALIDATION_REPORT.md`
- `doc/PHASE_1_5_VALIDATION_REPORT.md`
- `doc/PHASE_2_VALIDATION_REPORT.md`
- `doc/PHASE_3_VALIDATION_REPORT.md`
- `doc/AIR_SPECIFICATION.md`
- `doc/PROTOCOL_SECURITY_MODEL.md`
- `doc/PROVIDER_CAPABILITIES.md`
- `src/aegis/domain/contracts.py`
- `src/aegis/application/parallel_analysis.py`
- `src/aegis/application/routing.py`
- `src/aegis/application/privacy.py`
- `src/aegis/application/guarded_execution.py`
- `src/aegis/adapters/tamarillo.py`
- `src/aegis/adapters/switchyard_router.py`
- `src/aegis/adapters/http.py`
- `src/aegis/adapters/openai_provider.py`
- `src/aegis/adapters/native_providers.py`
- `src/aegis/adapters/provider_sse.py`
- `benchmarks/`
- `tests/`
- `aegis.example.toml`

Adapt these paths to the actual repository structure.

Before implementation:

- Record the starting Git commit.
- Run the existing test suite.
- Record linting and type-checking results.
- Establish existing classifier and routing baselines.
- Preserve historical benchmark results.
- Identify opportunities to extend existing abstractions.
- Create a reproducible Phase 4 experimental configuration.

Do not overwrite Phase 2 or Phase 3 evidence.

---

# Phase 4.1 — Complexity classification and intelligent routing

## 5. Continuous ordinal difficulty scoring

Replace the experimental dependence on discrete class predictions with a continuous difficulty score derived from Tamarillo's complete probability distribution.

Tamarillo produces:

- P(Hard)
- P(Moderate)
- P(Easy)

Define:

\[
S=P(\text{Hard})+0.5P(\text{Moderate})
\]

The resulting score must remain within [0, 1].

Implement this by extending the existing `ComplexityDistribution` abstraction.

Illustrative implementation:

```python
@dataclass(frozen=True)
class ComplexityDistribution:
    strong: float
    moderate: float
    weak: float

    @property
    def difficulty_score(self) -> float:
        return self.strong + 0.5 * self.moderate
```

Adapt the implementation to existing contracts.

Do not run Tamarillo multiple times merely to obtain separate probabilities.

Validate:

- All probabilities are finite.
- Probabilities lie between zero and one.
- Their sum is approximately one.
- Invalid distributions trigger safe fallback.

The continuous score represents ordinal difficulty, not the probability that a particular inference model will succeed.

The coefficient 0.5 is an ordinal midpoint assumption. Treat it as the primary experimental configuration rather than a proven optimal weight.

## 6. Two-threshold complexity classification

Introduce two configurable thresholds:

- `low_threshold`
- `high_threshold`

The configuration must enforce:

\[
0\leq\tau_{\text{low}}<\tau_{\text{high}}\leq1
\]

Define the following complexity regions:

\[
\text{Easy},\quad S<\tau_{\text{low}}
\]

\[
\text{Moderate},\quad
\tau_{\text{low}}\leq S<\tau_{\text{high}}
\]

\[
\text{Hard},\quad S\geq\tau_{\text{high}}
\]

Illustrative implementation:

```python
def difficulty_region(score, low, high):
    if score < low:
        return "easy"

    if score < high:
        return "moderate"

    return "hard"
```

Aegis currently uses efficient and capable model tiers.

Do not introduce a mandatory third model tier.

Evaluate the following moderate-region policies:

- Always select the capable tier.
- Prefer the efficient tier under separately calibrated conditions.
- Apply an uncertainty-aware secondary decision rule.
- Retain the existing Switchyard policy for the moderate region.

A conservative moderate policy is the initial safe configuration.

Note that when moderate and hard regions both select capable models, the upper threshold improves complexity classification but does not independently change tier selection.

Evaluate classification and actual routing decisions separately.

## 7. Separate uncertainty from difficulty

The current confidence cutoff contributes to unnecessary escalation.

A low maximum class probability does not necessarily imply that a prompt is difficult.

For example:

```text
P(Easy)     = 0.48
P(Moderate) = 0.47
P(Hard)     = 0.05
```

The existing confidence gate can reject this prediction despite the small hard-class probability.

The continuous difficulty score is:

```text
S = 0.05 + 0.5 × 0.47
S = 0.285
```

Retain uncertainty as a separate diagnostic signal.

Evaluate:

### Maximum class probability

\[
C=\max(P_H,P_M,P_E)
\]

### Probability margin

\[
M=P_{\text{highest}}-P_{\text{second-highest}}
\]

### Normalized entropy

\[
H=-\frac{\sum_i p_i\log p_i}{\log 3}
\]

Use the convention that zero-probability terms contribute zero.

Compare whether these signals help identify incorrect-efficient routing.

Do not introduce a second complex ML system.

Do not treat entropy, margin or softmax confidence as calibrated downstream success probabilities.

Preserve conservative fallback for:

- Invalid model outputs.
- Classifier failures.
- Timeouts.
- Unsupported inputs.
- Unreliable truncated inputs where configured.

## 8. Classification input selection

The current approach can classify unnecessarily large conversation histories.

Implement a dedicated `ClassificationInputSelector`.

This component must determine which portions of AIR are relevant to prompt complexity analysis.

Support the following strategies:

```text
full_conversation
latest_user
latest_user_with_context
head_tail
```

### Latest-user classification

Extract the most recent user message from the canonical request.

Exclude irrelevant previous messages, bulky assistant outputs and repetitive system instructions from the classifier input where safe.

Do not discard them from the actual inference request.

### Context-aware latest-user classification

Identify prompts that depend on earlier context, such as:

- Fix the bug in the previous code.
- Continue the previous explanation.
- Solve the second equation.
- Compare the two documents above.
- Explain your earlier answer.

For these cases, include a bounded amount of relevant historical context.

Use lightweight deterministic indicators rather than introducing another language model.

System instructions that materially affect the task must not be unconditionally discarded.

Likewise, RAG content must not be blindly removed when the requested task depends on it.

When context cannot be confidently separated from the instruction, use a documented fallback.

Maintain role boundaries and content ordering in the classification input.

## 9. Head-and-tail token selection

Tamarillo has a verified maximum input length of 2,048 tokens.

For selected classification inputs exceeding this limit, implement configurable head-and-tail token selection.

The intended allocation is approximately:

- First 25% of the available token budget.
- Last 75% of the available token budget.

Conceptually:

```text
Original input:

[Beginning] [Large middle section] [Ending]

Classifier input:

[Head] [Optional separator] [Tail]
```

For a nominal 2,048-token budget, this corresponds approximately to 512 head tokens and 1,536 tail tokens.

However, reserve the required budget for special tokens and any separator.

The actual ONNX input must never exceed the model's supported sequence length.

Implementation requirements:

- Use Tamarillo's actual tokenizer.
- Do not use character slicing as token slicing.
- Avoid decoding and re-encoding in a way that changes the effective token budget.
- Preserve valid special-token placement.
- Preserve attention masks and existing ONNX input requirements.
- Avoid allocating unbounded overflow representations.
- Record whether input selection omitted content.
- Preserve the original input for privacy inspection and provider execution.

Head-and-tail selection is a lossy classifier optimization. It does not guarantee that important instructions in the middle are preserved.

Test prompts where decisive instructions appear in the beginning, middle and end.

Do not treat truncated and complete classifier predictions as equally reliable without evidence.

## 10. Configurable long-context bypass

Introduce an optional pre-routing mechanism that skips Tamarillo for sufficiently long requests.

Illustrative configuration:

```toml
long_context_bypass = true
long_context_threshold = 4000
long_context_policy = "capable"
```

The proposed 4,000-token threshold is experimental.

Long inputs can consume significant CPU resources even when classifier inference provides little additional routing value.

However, long context does not automatically imply high reasoning difficulty.

Distinguish between:

- Context-window requirements.
- Reasoning complexity.
- Input processing workload.
- Expected generation workload.

An inexpensive model with a large context window may be suitable for long summarization or extraction tasks.

Evaluate these bypass policies:

| Policy | Behaviour |
|---|---|
| Disabled | Always attempt bounded classification |
| Conservative | Prefer capable models above threshold |
| Context-aware | Filter by full context capacity before complexity selection |
| Conditional | Bypass only when classification is unlikely to be reliable or useful |

Do not force a capable model that violates privacy, context or capability constraints.

If no capable model is eligible, use the existing documented fallback or rejection policy.

Never misrepresent a bypass decision as a successful complexity prediction.

The bypass must occur before expensive ONNX classification.

Reuse token-estimation work where possible to avoid computing the same information repeatedly.

## 11. Skip unnecessary classification

Avoid running Tamarillo when complexity analysis cannot influence the decision.

Examples:

- Only one model is eligible.
- All eligible models belong to the same tier and tier ordering cannot change the selection.
- An explicitly selected alias leaves no routing choice.
- The active strategy is lowest-cost routing without complexity analysis.
- A configured long-context bypass applies.
- A required provider extension restricts execution to one compatible model.

Preserve existing privacy processing.

Do not assume preliminary eligibility is final: detected sensitive information and sanitized payload size can further restrict candidates.

Record classifier-skip reasons using non-content operational telemetry.

## 12. Switchyard integration evaluation

The existing adapter passes:

```python
"p_solve": 1 - score
```

This assumes that inverse difficulty is equivalent to model success probability.

That relationship has not been empirically established.

Do not pass the new continuous difficulty score into a success-probability field and claim that the resulting value is calibrated.

Retain Switchyard as a baseline.

Implement an alternative direct threshold-based `TierRouter` that satisfies the existing routing interface.

Compare:

```text
Existing policy:

Tamarillo strong probability
    → Confidence cutoff
    → Switchyard
    → Model tier
```

```text
Proposed policy:

Tamarillo probability distribution
    → Continuous difficulty
    → Uncertainty analysis
    → Calibrated thresholds
    → Model tier
```

Direct threshold routing must preserve:

- Eligible candidate restrictions.
- Privacy authorization.
- Model alias restrictions.
- Context limits.
- Provider extension requirements.
- Circuit-breaker state.
- Retry and fallback behaviour.
- Existing cost-aware ranking.

Switchyard should remain available through configuration even if the direct policy performs better.

Do not remove it until comparative results justify that decision.

## 13. Configuration design

Introduce backward-compatible configuration for the experimental routing policies.

Illustrative TOML:

```toml
[routing.complexity]

scoring_strategy = "continuous"
routing_policy = "threshold"

low_threshold = 0.30
high_threshold = 0.65

moderate_policy = "capable"

uncertainty_strategy = "diagnostic"

input_strategy = "latest_user_with_context"

max_classifier_tokens = 2048
truncation_strategy = "head_tail"
head_ratio = 0.25

long_context_bypass = false
long_context_threshold = 4000
long_context_policy = "capable"

skip_single_candidate = true
skip_single_tier = true
```

These are proposed fields, not existing configuration.

Integrate them with the repository's actual settings model.

The example thresholds are not calibrated defaults.

Preserve existing configurations and document migration behaviour.

Keep experimental functionality explicitly selectable until evaluation supports changing defaults.

## 14. Complexity evaluation and calibration

Reuse the existing 517-prompt dataset:

- 132 calibration prompts.
- 385 historical held-out prompts.

Because historical held-out results have already influenced Phase 4 design, do not describe repeated evaluation on these examples as completely independent final validation.

Create a fresh frozen evaluation set with independently written prompts and disjoint scenario families.

Include:

- Easy, moderate and hard English tasks.
- Context-dependent conversation turns.
- Long but simple prompts.
- Long reasoning-intensive prompts.
- Instructions located in the middle of long inputs.
- Code explanation.
- Code generation.
- Debugging.
- Mathematics.
- Summarization.
- Classification.
- Information extraction.
- Multi-step instructions.
- Hindi and Gujarati examples.
- Mixed-language prompts.

Aim for approximately 300 or more fresh examples if reliable annotation is feasible. Prefer accurate labels over artificially inflating dataset size.

Document:

- Labeling rubric.
- Dataset provenance.
- Ambiguous examples.
- Language distribution.
- Task category distribution.
- Length distribution.
- Potential dataset overlap.

Clearly distinguish rubric-defined prompt difficulty from measured weak-model sufficiency.

Do not create complexity labels from Tamarillo's own predictions.

### Threshold selection

Perform grid search over the lower and upper thresholds using calibration data only.

Select an operating point based on:

- Macro F1.
- Moderate-class recall.
- Easy-tier utilization.
- Incorrect-efficient routing.
- Hard-task under-routing.
- Confidence and coverage trade-offs.

Use an explicit incorrect-efficient routing constraint rather than optimizing classification accuracy alone.

A proposed initial constraint is not to exceed the historical 10% incorrect-efficient rate among moderate and hard prompts on comparable evaluation data.

Attempt to improve this constraint rather than treating 10% as universally acceptable.

Lock selected thresholds before evaluating the fresh final test set.

Report uncertainty intervals where sample sizes permit.

If no configuration improves the baseline without violating the error constraint, retain the baseline.

## 15. Routing ablation study

Run the following controlled experiments.

| Experiment | Configuration |
|---|---|
| R0 | Existing Tamarillo + Switchyard baseline |
| R1 | Hard probability without confidence cutoff |
| R2 | Continuous difficulty scoring |
| R3 | Continuous scoring + uncertainty-aware routing |
| R4 | Continuous scoring + latest user turn |
| R5 | Latest user turn + bounded relevant context |
| R6 | Head-and-tail token selection |
| R7 | Configurable long-context bypass |
| R8 | Skip unnecessary classification |
| R9 | Combined best-performing configuration |

Use shared prompts, model artifacts and controlled settings.

Isolate the contribution of each optimization.

Measure:

- Three-class accuracy.
- Macro and weighted F1.
- Per-class precision and recall.
- Confusion matrices.
- Moderate-class discrimination.
- Incorrect-efficient rate.
- Hard-prompt under-routing rate.
- Unnecessary escalation.
- Classifier abstention.
- Classification coverage.
- Classifier bypass rate.
- ONNX calls per request.
- Classifier P50, P95 and P99 latency.
- CPU utilization.

Additionally report breakdowns by language, task category and token length.

Do not report bypassed or failed predictions as correct classifications.

---

# Phase 4.2 — Privacy detection and policy improvements

## 16. Cross-message sensitive information detection

The current privacy processor scans messages independently.

This can miss fragmented sensitive information distributed across conversation turns.

Implement a bounded cross-message detection mechanism.

For example:

```text
Message 1: My email address starts with alice@
Message 2: example.com
```

A detector should be able to recognize the related fragments without assuming that every adjacent message belongs to one continuous string.

Retain existing per-message detection as the primary privacy mechanism.

Add a complementary contextual detection pass focused initially on:

- Email addresses.
- Phone numbers.
- API credentials.
- Authentication tokens.
- Account identifiers.
- Other strongly structured sensitive values.

### Bounded contextual windows

Construct bounded candidate windows using nearby messages and relevant boundary regions.

Consider:

- Adjacent user messages.
- Explicit continuation indicators.
- Partial structured patterns.
- Limited intervening assistant messages.
- Role-aware context.
- Maximum window size.

Do not concatenate an entire conversation without boundaries.

Avoid combining arbitrary unrelated fragments.

Prefer deterministic structured detection for clearly fragmented identifiers before introducing expensive additional NER passes.

### Offset preservation

Maintain a mapping between contextual detection windows and original AIR messages.

Illustrative representation:

```python
@dataclass(frozen=True)
class MessageSpan:
    message_index: int
    start: int
    end: int
```

A contextual entity may reference multiple original message spans.

Project every detected fragment back into its original location.

Requirements:

- Correct Unicode offsets.
- Preserve message ordering.
- Preserve content-block boundaries.
- Merge duplicate detections.
- Resolve overlapping detections.
- Preserve entity categories.
- Apply the strictest applicable privacy policy.
- Never leave a known sensitive fragment unsanitized because the entity spans multiple messages.

For tokenization, explicitly define how fragmented values are represented and restored.

Do not simply duplicate the full entity placeholder across every fragment.

Prefer segment-aware mappings or conservative redaction where faithful reconstruction cannot be guaranteed.

### Scope limitation

This improvement applies to messages present in the current inference request.

Do not introduce persistent conversation surveillance or claim detection across separate requests whose earlier content is unavailable.

## 17. Cross-message privacy evaluation

Create independent positive and negative fixtures.

Positive scenarios:

- Emails fragmented across turns.
- Credentials fragmented across content blocks and messages.
- Split phone numbers.
- Identifier continuation across roles.
- Whitespace and punctuation variations.
- Unicode normalization cases.

Negative scenarios:

- Unrelated fragments that happen to resemble an identifier.
- Discussions of credential formats without actual sensitive values.
- Conversations that change topics.
- Similar identifiers belonging to different entities.
- Ordinary code and mathematical expressions.

Measure:

- Character-level recall.
- Exact-span recall.
- Exact typed-span recall.
- Precision.
- False-positive character coverage.
- Residual sensitive fragment exposure.
- Cross-message detection latency.
- Additional ONNX calls.

Compare:

1. Existing message-level detection.
2. Message-level detection plus deterministic boundary analysis.
3. Message-level detection plus bounded contextual analysis.

Keep the simplest approach that materially improves recall without unacceptable over-redaction.

Do not claim perfect privacy protection.

## 18. Universal per-request sensitivity controls

Introduce a protocol-independent gateway header:

```http
X-Aegis-Sensitivity: confidential
```

Support values consistent with existing sensitivity semantics:

```text
normal
confidential
restricted
```

Make the header available across:

- OpenAI inbound.
- Anthropic inbound.
- Gemini inbound.
- Canonical Aegis inbound.

The header must never be forwarded to external providers.

The final effective policy must combine:

- Deployment privacy rules.
- Entity-specific rules.
- Existing request-body sensitivity, where supported.
- Header-based sensitivity.
- Authorized destinations.

A request header may strengthen restrictions but never weaken deployment policy.

If both a body sensitivity field and header are provided, apply the strictest effective restriction.

Reject invalid or ambiguous header values.

Test duplicate headers and conflicting restrictions.

Do not allow native protocol endpoints to bypass sensitivity enforcement.

---

# Phase 4.3 — Performance and cost optimization

## 19. Provider-aware token estimation

Replace exclusive reliance on UTF-8 byte length with a provider-aware token-estimation abstraction.

Illustrative interface:

```python
class TokenEstimator(Protocol):
    def estimate_input(
        self,
        request: InferenceRequest,
        model: RegisteredModel,
    ) -> TokenEstimate:
        ...
```

A token estimate should distinguish:

- Estimated content tokens.
- Protocol-specific overhead.
- Estimation method.
- Whether the count is exact or approximate.
- Conservative context-budget estimate.

Implement a small local tokenizer registry.

Use provider-compatible tokenizers where their availability and licensing permit.

For unknown tokenizers, retain an explicitly documented conservative fallback.

Do not call external token-counting APIs with raw prompts.

Do not assume that one tokenizer is accurate for every provider.

Include the full sanitized request, system instructions and relevant generation controls when determining context fit.

Account for stop sequences and protocol framing where relevant.

Cache reusable token-count calculations within a request to avoid repeated work.

### Separate context safety from estimated expenditure

The context-capacity decision should use a conservative token budget.

The expected monetary cost decision should use the best available realistic token estimate.

A conservative context estimate may intentionally overestimate usage, while a cost estimate should minimize systematic bias.

Never weaken context safety merely to make estimated costs appear lower.

## 20. Expected output length estimation

The enforced output-token maximum is not necessarily the expected generated output length.

Introduce a lightweight heuristic `OutputTokenEstimator`.

Use signals such as:

- Task category.
- Explicit requested response length.
- Number of requested items.
- Classification versus free-form generation.
- Structured extraction workload.
- Input length for summarization or translation.
- Available non-content historical usage statistics, if appropriate.

Do not train a new model.

Clamp estimated output tokens to valid bounds.

Maintain separate values for:

```text
max_output_tokens
expected_output_tokens
actual_output_tokens
```

The enforced maximum must continue to be used for context-safety checks and provider generation constraints.

Expected output length should be used only for approximate cost ranking.

Actual usage must remain the source of recorded inference expenditure.

Where provider-specific reasoning tokens are billed, represent that uncertainty rather than assuming all generated tokens are user-visible.

## 21. Improved cost estimation

Estimate candidate cost using:

\[
\widehat C_m=
\frac{
\widehat T_{\text{input},m}P_{\text{input},m}
+
\widehat T_{\text{output},m}P_{\text{output},m}
}{10^6}
\]

Extend this calculation where verified pricing and cache semantics permit.

Support:

- Input pricing.
- Output pricing.
- Cached input pricing.
- Cache creation pricing, where applicable.
- Provider-specific reasoning token accounting.

Do not assume cache hits before they are observed unless explicitly modeling an experimental expectation.

Unknown pricing must remain unknown, not zero.

Preserve decimal arithmetic for monetary calculations.

Separate:

- Estimated cost before routing.
- Observed provider-reported usage.
- Hypothetical paid-tier equivalent expenditure.
- Actual billed expenditure.

Validate token estimates against recorded Phase 2 usage and new live usage where available.

Report absolute error, relative error, systematic bias and cost-ranking disagreements.

Do not claim provider-exact token counts without verification.

## 22. Privacy-safe detection caching

Repeated conversation histories currently result in redundant message-level privacy inference.

Introduce an optional bounded in-memory detection cache.

Cache only detector results that can be safely reused.

Do not cache complete inference responses as part of this phase.

### Cache design

Use a keyed cryptographic digest of the exact message content.

Include relevant dimensions in the cache identity:

- Detector model revision.
- Detector configuration.
- Detection threshold.
- Normalization version.
- Recognizer configuration.
- Message role when relevant.
- Application or tenant namespace where available.

Use a process-local secret key for message digest generation.

Do not use an ordinary predictable content hash for sensitive short strings.

Cached results should contain the minimum necessary metadata, such as:

- Entity category.
- Start offset.
- End offset.
- Confidence.
- Relevant detector provenance.

Do not cache:

- Raw message text.
- Detected secret values.
- Entity vault contents.
- Request-specific placeholder mappings.
- Prepared-request signatures.
- Final destination authorization.
- Final privacy decisions.

Detection offsets are still sensitive metadata and must be protected through bounded retention and namespace isolation.

### Resource limits

Support:

- Maximum entry count.
- Maximum approximate byte size.
- TTL expiration.
- LRU or equivalent bounded eviction.
- Cache enable/disable configuration.
- Cache clearing.
- Model-version invalidation.

The cache must not persist to disk.

### Policy correctness

Reuse only detection results.

Reevaluate privacy policies for every request.

Create fresh tokenization mappings and prepared-request signatures for every request.

Contextual cross-message detection must still run when applicable.

Do not assume a cached isolated-message result covers contextual sensitive information.

### Concurrent access

Ensure safe concurrent cache access.

If duplicate detection calls are coalesced, bound the number of in-flight operations.

Cancellation of one request must not corrupt another request's detection result.

Prevent unbounded per-key synchronization state.

## 23. Complexity result caching

Implement a separate optional cache for Tamarillo classification results.

Cache the complete validated probability distribution for an identical selected classifier input.

Include:

- Model revision.
- Tokenizer version.
- Classification input strategy.
- Truncation configuration.
- Selected input digest.
- Context-dependent features if they affect the classification.

Do not cache final routing decisions.

Routing decisions depend on provider availability, pricing, authorization and request-specific capabilities.

Apply the same privacy-safe digest, retention and namespace principles as the detection cache.

Measure whether complexity caching provides sufficient hit rates to justify its overhead.

If benefits are negligible, leave it disabled or omit it with documented evidence.

## 24. Cache performance validation

Benchmark realistic repeated-history workloads.

Use conversations containing:

- 5 turns.
- 10 turns.
- 20 turns.
- 50 turns.

Compare:

- No caching.
- Detection caching only.
- Complexity caching only.
- Combined caching.

Measure:

- Detector invocation count.
- Tamarillo invocation count.
- Cache hit and miss rates.
- Cache eviction rate.
- Request latency.
- CPU utilization.
- Peak and steady-state memory.
- Throughput.

Include cold-cache and warm-cache scenarios.

Test:

- Changed message content.
- Changed detector settings.
- Changed privacy rules.
- Cross-request isolation.
- Cross-namespace isolation.
- Expired cache entries.
- Concurrent requests.
- Cancellation.
- Cache exhaustion.

Do not sacrifice privacy correctness for cache hit rate.

## 25. Bounded ingress admission

The gateway currently authenticates requests before buffering their bodies, but execution admission occurs later.

Introduce an ingress resource bound to limit concurrent body reading and JSON parsing.

Preserve existing authentication, request body limits and body-read deadlines.

The intended flow is:

```text
Authenticate
    → Rate limit
    → Bounded ingress admission
    → Bounded request body read
    → JSON parsing
    → AIR normalization
    → Existing execution admission
    → Privacy and routing
```

Avoid holding ingress permits unnecessarily throughout long-running inference.

Define how parsed requests are transferred into bounded execution admission.

Do not introduce an unbounded intermediate queue.

Ensure permits are released on:

- Authentication failure where applicable.
- Invalid requests.
- Parsing errors.
- Timeouts.
- Client cancellation.
- Normal completion.
- Execution admission failure.

Test saturation with authenticated clients.

Ensure health and readiness endpoints remain appropriately accessible.

## 26. Bounded upstream responses

Existing output-token limits do not guarantee that an upstream provider returns a bounded HTTP response.

Introduce maximum buffered provider-response byte limits.

Apply equivalent limits across:

- Generic OpenAI-compatible adapters.
- Gemini compatibility adapter.
- Native Gemini adapter.
- Native Anthropic adapter.

Read buffered provider responses incrementally where necessary.

Reject oversized responses before complete JSON parsing.

Do not rely solely on the `Content-Length` header.

Account for decoded response size and compressed response expansion.

Preserve:

- Request deadlines.
- Connection cleanup.
- Safe error serialization.
- Usage accounting where reliably available.
- Existing retry restrictions.

For streaming responses, preserve bounded SSE framing and evaluate an appropriate cumulative output bound.

Do not buffer complete streams.

Oversized or interrupted streams must not emit a successful completion marker.

## 27. Configuration and telemetry

Add backward-compatible configuration for new performance controls.

Illustrative configuration:

```toml
[performance]

max_ingress_requests = 16
max_upstream_response_bytes = 2000000

[performance.detection_cache]

enabled = false
max_entries = 4096
max_bytes = 16777216
ttl_seconds = 300

[performance.complexity_cache]

enabled = false
max_entries = 1024
max_bytes = 4194304
ttl_seconds = 300
```

These values are proposed experimental starting points.

Benchmark before selecting deployment defaults.

Record aggregate operational metrics such as:

```text
classifier_calls_total
classifier_skipped_total
classifier_abstentions_total
classifier_truncated_total
classifier_latency_ms

detection_cache_hits_total
detection_cache_misses_total
detection_cache_evictions_total

complexity_cache_hits_total
complexity_cache_misses_total

ingress_rejections_total
upstream_response_limit_rejections_total

efficient_model_selections_total
capable_model_selections_total

estimated_input_tokens
observed_input_tokens
estimated_output_tokens
observed_output_tokens
```

Integrate with existing telemetry conventions rather than introducing a large new observability stack.

Avoid high-cardinality or sensitive labels.

Never include raw prompt text, sensitive values, token identifiers, API credentials or full content hashes in telemetry.

---

# Phase 4.4 — Final experimental validation

## 28. Resume incomplete Phase 2 experiments

Inspect the existing Phase 2 request ledger and experiment checkpoints.

Resume incomplete experiments rather than restarting completed cases.

Preserve:

- Existing frozen datasets.
- Existing model identifiers and versions where still available.
- Existing grading rules.
- Completed observations.
- Attempt counts.
- Historical usage and cost records.

Do not mix results from materially different model versions or generation settings without explicitly separating the experimental cohorts.

If Phase 4 changes the sanitized inputs or request fingerprints, do not append those observations to the original matched Phase 2 cohort as if they were equivalent.

Use a separately identified experiment configuration.

The remaining experiments should cover:

- Paired routing outcomes.
- Privacy impact on downstream answer quality.
- Matched end-to-end latency.
- Repeat consistency.
- Efficient versus capable model comparison.

Use deterministic grading where possible.

For coding tasks, execute generated code only within an appropriately isolated and resource-limited evaluation environment.

If safe execution is unavailable, restrict grading to static or exact-answer tasks.

## 29. External inference budget

The monetary budget remains $0.

Use only a verified free-tier Gemini deployment with billing disabled.

Do not assume current model availability, pricing or quota limits.

Before making live calls:

- Verify model availability.
- Verify owner-confirmed free-tier access.
- Verify current quota constraints.
- Inspect previous attempt ledgers.
- Calculate the remaining experiment budget.
- Prevent duplicate calls.
- Preserve the existing budget and retry controls.

Set an initial Phase 4 cap of no more than 100 new external generation attempts, including retries and failed attempts, or less if the verified available quota requires it.

This is a maximum, not a target.

Stop safely on HTTP 429 according to existing quota-handling rules.

Do not rotate API keys, create additional accounts or bypass quota controls.

Do not send real personal information or real credentials.

Use synthetic or public evaluation prompts only.

If external access is unavailable, complete offline validation and mark live experiments as not evaluated.

Do not block delivery of the offline implementation because a provider quota is exhausted.

## 30. Live cross-protocol inference validation

Use the existing Gemini free-tier access to validate Phase 3 native provider architecture.

Test these six core paths:

| Inbound SDK | Outbound provider | Mode |
|---|---|---|
| OpenAI | Native Gemini | Buffered |
| OpenAI | Native Gemini | Streaming |
| Anthropic | Native Gemini | Buffered |
| Anthropic | Native Gemini | Streaming |
| Google GenAI | Native Gemini | Buffered |
| Google GenAI | Native Gemini | Streaming |

Use actual pinned SDKs against a running gateway.

Verify:

- Client request parsing.
- AIR normalization.
- Native Gemini request serialization.
- Provider response parsing.
- Usage accounting.
- Completion reasons.
- Streaming event translation.
- Response reconstruction.
- Gateway authentication.
- Provider credential isolation.

Run a small smoke test before allocating more quota.

Do not claim that successful Gemini tests establish live Anthropic or OpenAI outbound compatibility.

Keep those statuses separately documented as mock validated unless live evidence exists.

## 31. Downstream routing comparison

Compare the following routing strategies:

1. Always capable.
2. Always efficient.
3. Existing Tamarillo + Switchyard.
4. Existing lowest-cost strategy.
5. Continuous difficulty threshold routing.
6. Continuous routing with uncertainty handling.
7. Combined optimized routing.
8. Retrospective oracle.

The oracle is a hindsight reference, not a deployable routing policy.

Where model responses have already been collected for identical sanitized requests, replay routing strategies against those paired observations instead of repeatedly calling providers.

Do not reuse observations where request semantics or model settings differ.

Measure:

- Task success rate.
- Mean quality score.
- Incorrect-efficient rate based on actual downstream outcomes.
- Unnecessary-capable rate.
- Estimated inference expenditure.
- Cost per successful task.
- Latency.
- Efficient-tier utilization.
- Quality-cost trade-off.

Distinguish between:

- Incorrect-efficient routing based on complexity rubric labels.
- Actual efficient-model failure where a capable model succeeds.
- Efficient-model failure where both models fail.

These are different outcomes.

Report paired comparisons using identical task sets and complete relevant usage evidence.

Include denominators and uncertainty intervals.

A suggested exploratory objective is at least 20% estimated cost reduction against always-capable routing with no more than a five-percentage-point observed success-rate reduction.

This is an engineering target, not a guaranteed outcome or an established noninferiority result.

Do not claim that the quality constraint has been established statistically unless the available sample and confidence intervals support it.

## 32. Final performance benchmark

Compare the Phase 3 baseline with Phase 4 under controlled conditions.

### Workload categories

- Short single-turn prompts.
- Moderate-length prompts.
- Long summarization prompts.
- Long reasoning prompts.
- Multi-turn conversations.
- Repeated conversation histories.
- Privacy-heavy requests.
- Mixed inbound protocols.
- Buffered inference.
- Streaming inference.

### Concurrency levels

Evaluate representative levels such as:

```text
1, 4, 8, 16, 32 concurrent clients
```

Use deterministic mock providers for sustained workloads.

Do not consume external provider quota during load testing.

Run sufficiently long workloads to identify memory growth and resource leaks, including a representative sustained-load soak test.

### Required metrics

- End-to-end P50, P95 and P99 latency.
- Gateway-only latency.
- Privacy inference latency.
- Complexity inference latency.
- Token-estimation latency.
- Cache lookup overhead.
- ONNX invocation count.
- Time to first visible streamed content.
- Throughput and goodput.
- Request rejection rate.
- CPU utilization.
- Peak and steady-state memory.
- Ingress queue pressure.
- Native executor queue pressure.

Report hardware, runtime configuration, warm-up procedure and sample counts.

Keep workload definitions identical when comparing versions.

Do not sum overlapping concurrent execution spans as if they were sequential.

Report successful-request latency alongside rejection rates.

Do not claim a performance improvement if the gateway merely rejects more requests.

## 33. Full optimization ablation study

Evaluate the cumulative system changes.

| Experiment | Enabled optimization |
|---|---|
| P0 | Existing Phase 3 baseline |
| P1 | Continuous routing only |
| P2 | Classification input selection |
| P3 | Head-and-tail selection |
| P4 | Classifier bypass and unnecessary-call skipping |
| P5 | Improved token estimation |
| P6 | Cross-message privacy detection |
| P7 | Detection caching |
| P8 | Complexity caching |
| P9 | Combined optimized configuration |

Measure both the benefit and overhead of every optimization.

Cross-message detection may increase computational cost while improving privacy coverage. Report that trade-off rather than requiring every change to reduce latency.

Where optimizations interact, include targeted isolated comparisons.

Do not enable a feature merely because it was included in the original plan.

Use experimental evidence to decide which features belong in the recommended configuration.

---

# Phase 4.5 — Testing, documentation and portfolio-ready release

## 34. Testing requirements

Preserve all existing tests.

Add comprehensive tests for the following.

### Continuous complexity scoring

- Probability validation.
- Difficulty score boundaries.
- Threshold validation.
- Exact threshold equality.
- Moderate-region policies.
- Uncertainty calculations.
- Classifier failures.
- Bypass behaviour.
- Correct model-tier selection.

### Classification input handling

- Latest user turn.
- Context-dependent instructions.
- Multiple user messages.
- Missing user messages.
- Large system instructions.
- Long assistant messages.
- Head-and-tail selection.
- Special-token accounting.
- Unicode input.
- Middle-instruction omission.
- Preservation of the complete inference request.

### Privacy

- Cross-message sensitive entities.
- Offset projection.
- Fragmented credentials.
- False-positive scenarios.
- Overlapping detections.
- Strictest-policy resolution.
- Universal sensitivity headers.
- Conflicting sensitivity controls.
- Detection failures.
- Zero outbound requests for blocked requests.

### Caching

- Hit and miss behaviour.
- TTL expiration.
- Bounded capacity.
- Eviction.
- Model-version invalidation.
- Policy reevaluation.
- Fresh request-scoped tokenization.
- Cross-namespace isolation.
- Concurrent access.
- Cancellation.
- Memory limits.

### Resource management

- Ingress saturation.
- Request read timeout.
- Invalid JSON.
- Excessive body size.
- Oversized upstream responses.
- Compressed-response limits.
- Provider connection cleanup.
- Streaming interruption.
- Permit release.
- Repeated cancellation.
- Recovery after overload.

### Regression

- OpenAI SDK compatibility.
- Anthropic SDK compatibility.
- Gemini SDK compatibility.
- Canonical API compatibility.
- All supported Phase 3 protocol combinations.
- Signed prepared-request integrity.
- Capability filtering.
- Authorized retries and fallback.
- Streaming reconstruction.
- Usage accounting.

Use property-based tests where appropriate.

Run the complete repository quality checks.

For example:

```bash
uv sync --locked --dev --group sdk

uv run ruff check .
uv run ruff format --check .
uv run mypy src

uv run --group sdk \
  --with-requirements benchmarks/requirements.txt \
  pytest tests benchmarks/tests
```

Adapt commands to the actual repository configuration.

Do not remove existing tests to make new implementations pass.

## 35. Suggested implementation structure

Extend the existing repository incrementally.

An illustrative structure is:

```text
src/aegis/
├── domain/
│   └── contracts.py
│
├── application/
│   ├── ports.py
│   ├── parallel_analysis.py
│   ├── complexity.py
│   ├── classification_input.py
│   ├── threshold_router.py
│   ├── token_estimation.py
│   ├── contextual_detection.py
│   ├── privacy.py
│   ├── routing.py
│   └── guarded_execution.py
│
└── adapters/
    ├── tamarillo.py
    ├── switchyard_router.py
    ├── detection_cache.py
    ├── complexity_cache.py
    ├── tokenizers.py
    ├── http.py
    ├── openai_provider.py
    ├── native_providers.py
    └── provider_sse.py

benchmarks/
├── datasets/
│   ├── complexity/
│   ├── contextual_privacy/
│   └── outcomes/
│
├── runners/
│   ├── phase4_complexity.py
│   ├── phase4_privacy.py
│   ├── phase4_cache.py
│   ├── phase4_tokens.py
│   ├── phase4_load.py
│   └── phase4_analysis.py
│
└── results/
    └── phase4/
```

This structure is illustrative.

Avoid unnecessary modules, abstractions and directory reorganization.

Reuse existing benchmark runners where possible.

## 36. Required benchmark charts

Produce readable charts covering:

### Complexity classification

- Baseline versus optimized confusion matrices.
- Per-class recall.
- Continuous difficulty-score distributions.
- Threshold sensitivity.
- Uncertainty versus routing error.
- Incorrect-efficient versus efficient-utilization trade-off.
- Classification latency by token length.
- Performance by task category and language.

### Privacy

- Character-level recall comparison.
- Cross-message detection improvement.
- False-positive comparison.
- Contextual detection overhead.

### Performance

- Cold-cache versus warm-cache latency.
- Detector invocation counts by conversation length.
- Cache hit rates.
- Throughput versus concurrency.
- P95 latency versus concurrency.
- Memory utilization.
- Classifier bypass savings.

### Cost and downstream quality

- Routing strategy success rates.
- Estimated inference costs.
- Cost per successful task.
- Quality-cost Pareto frontier.
- Efficient versus capable selection distribution.
- Expected versus actual token usage.

Only generate charts supported by measured data.

Do not create fabricated curves for unexecuted experiments.

## 37. Required deliverables

Create:

```text
doc/PHASE_4_VALIDATION_REPORT.md
doc/COMPLEXITY_ROUTING.md
doc/CONTEXTUAL_PRIVACY.md
doc/PERFORMANCE_OPTIMIZATION.md
doc/FINAL_EVALUATION.md
```

Consolidate documents where appropriate to avoid unnecessary duplication.

Also provide:

```text
benchmarks/results/phase4/
```

Include:

- Machine-readable experimental results.
- Dataset provenance.
- Dataset checksums.
- Baseline comparisons.
- Selected thresholds.
- Threshold-selection methodology.
- Ablation results.
- Performance measurements.
- Compatibility evidence.
- Test summaries.
- Live attempt records without credentials.
- Generated charts.
- Reproduction commands.

The Phase 4 validation report must contain:

1. Executive summary.
2. Starting and final implementation revisions where available.
3. Existing problems.
4. Implemented changes.
5. Continuous difficulty methodology.
6. Threshold calibration.
7. Classification input experiments.
8. Switchyard comparison.
9. Cross-message privacy evaluation.
10. Token estimation results.
11. Detection cache results.
12. Complexity cache results.
13. Resource management validation.
14. Live cross-protocol compatibility.
15. Downstream routing evaluation.
16. Cost-quality analysis.
17. Full ablation study.
18. Performance benchmarks.
19. Security regression results.
20. Failed experiments.
21. Unresolved limitations.
22. Recommended configuration.
23. Reproduction instructions.

## 38. README and portfolio presentation

Update the main README to clearly explain Aegis.

Include:

- Concise problem statement.
- Project objectives.
- Architecture diagram.
- Universal AIR architecture.
- Supported client protocols.
- Supported provider protocols.
- Privacy workflow.
- Continuous complexity routing.
- Capability-aware model selection.
- Caching architecture, where enabled.
- Quick-start instructions.
- Example TOML configuration.
- SDK usage examples.
- Benchmark highlights.
- Known limitations.
- Links to detailed validation reports.

Provide a reproducible local demonstration script showing:

1. A client sends a request containing synthetic sensitive information.
2. Aegis applies privacy processing.
3. Aegis determines prompt complexity.
4. Aegis selects an eligible model.
5. The approved request reaches a recording mock provider or verified live provider.
6. Aegis reconstructs the supported response.
7. The response is returned in the client's original SDK format.

A deterministic mock-based demonstration must work without external API credentials.

An optional live demonstration may use verified free-tier Gemini access.

Do not require a graphical dashboard.

Do not represent Aegis as a production-proven enterprise product.

Present measured improvements with their dataset and benchmark conditions.

---

## 39. Phase 4 acceptance criteria

| Requirement | Expected result |
|---|---|
| New ML model training | None |
| Existing models retained | Yes |
| Continuous difficulty scoring | Implemented |
| Two-threshold classification | Implemented and evaluated |
| Moderate-class discrimination | Measurable comparison |
| Incorrect-efficient routing | Controlled and reported |
| Easy-prompt escalation | Reduced if supported by evidence |
| Uncertainty handling | Explicit and evaluated |
| Latest-user classification | Implemented |
| Context-dependent classification | Supported and evaluated |
| Head-and-tail token selection | Implemented |
| Long-context bypass | Configurable and evaluated |
| Unnecessary classifier calls | Avoided where safe |
| Switchyard comparison | Completed offline |
| Cross-message privacy detection | Implemented and evaluated |
| Sensitivity headers | Consistent across protocols |
| Provider-aware token estimation | Implemented |
| Expected output estimation | Separated from enforced limits |
| Detection cache | Bounded and privacy-safe |
| Complexity cache | Evaluated; retain only if justified |
| Ingress limits | Implemented and tested |
| Upstream response limits | Implemented and tested |
| Phase 3 compatibility | Preserved |
| Live Gemini protocol validation | Attempted within verified quota |
| Downstream cost-quality evaluation | Completed where quota permits |
| Full ablation study | Completed for implemented features |
| Existing regression tests | Passing |
| Paid inference expenditure | $0 |
| Documentation and demo | Updated |

Mark each criterion as:

- Achieved.
- Partially achieved.
- Failed.
- Not evaluated.

Do not declare a target achieved solely because its implementation exists.

## 40. Implementation order

Execute Phase 4 in the following order.

### Stage A — Baseline and routing

1. Inspect repository.
2. Establish reproducible baselines.
3. Implement continuous difficulty scoring.
4. Implement threshold-based routing.
5. Implement uncertainty analysis.
6. Calibrate thresholds.
7. Compare direct routing with Switchyard.

### Stage B — Classification efficiency

1. Implement classification input selection.
2. Implement context-dependent input handling.
3. Implement head-and-tail selection.
4. Implement long-context bypass.
5. Skip unnecessary classification.
6. Run routing ablation experiments.

### Stage C — Privacy

1. Implement bounded cross-message detection.
2. Implement offset projection.
3. Evaluate fragmented sensitive information.
4. Implement universal sensitivity headers.
5. Run privacy regression tests.

### Stage D — Performance

1. Implement improved token estimation.
2. Implement expected output estimation.
3. Improve cost ranking.
4. Implement bounded detection caching.
5. Evaluate complexity caching.
6. Implement ingress and upstream response limits.
7. Run controlled performance benchmarks.

### Stage E — Final evaluation

1. Validate actual SDK compatibility.
2. Resume incomplete Phase 2 experiments where possible.
3. Run live Gemini cross-protocol smoke tests.
4. Compare downstream routing strategies.
5. Complete ablation studies.
6. Run the full regression suite.
7. Generate charts.
8. Update documentation and demonstration.

Each stage must be independently testable.

Do not attempt every optimization in a single large refactor.

## 41. Final engineering principles

The following principles are mandatory:

- Difficulty is not the probability of downstream success.
- Uncertainty is not automatically high complexity.
- Long context is not automatically difficult reasoning.
- Classification truncation must never truncate privacy inspection or actual provider requests.
- Cached detection results must never replace request-specific policy evaluation.
- Expected output tokens must not replace enforced generation limits.
- No routing optimization may bypass destination authorization.
- Unknown token usage or cost must not be represented as zero.
- Mock validation must remain distinguishable from live validation.
- Optimization claims must be backed by reproducible evidence.

The final objective of Phase 4 is not to maximize Aegis's feature count.

It is to deliver a lightweight, experimentally evaluated, privacy-aware inference gateway with reliable multi-protocol support, improved complexity-based routing and measurable computational efficiency.

Begin by inspecting the repository and reproducing the existing baselines.

Implement, test and benchmark the proposed improvements. Do not stop after writing architectural documentation.

If an experiment fails to improve the baseline, document the negative result and retain the safer or better-performing implementation.

Deliver a working, tested, documented portfolio-ready release of Aegis.