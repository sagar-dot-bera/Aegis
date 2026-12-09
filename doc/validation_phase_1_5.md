# Aegis — Phase 1.5: Privacy and Performance Optimization

## 1. Objective

Improve Aegis based on the measured weaknesses identified during Phase 1 offline validation.

Before implementing any changes, thoroughly inspect:

- `doc/OFFLINE_VALIDATION_REPORT.md`
- `doc/AEGIS_IMPROVEMENT_PLAN.md`
- `benchmarks/README.md`
- Existing benchmark results and raw measurements.
- Existing privacy, routing and concurrency implementations.

Preserve the current architecture, technology stack and privacy guarantees.

This phase must not require external generative LLMs, paid API calls or custom model training.

## 2. Current Performance Baseline

Use the Phase 1 measurements as the baseline for comparison.

| Metric | Phase 1 result |
|---|---:|
| Hybrid character-level PII recall | 93.67% |
| Hybrid precision | 90.43% |
| Hybrid F1 | 92.02% |
| Clean-input recall | 97.38% |
| Noisy-input recall | 91.44% |
| API key coverage | 82.88% |
| Payment card coverage | 86.73% |
| Phone number coverage | 90.60% |
| Requests containing uncovered sensitive characters | 15.91% |
| Typed exact-match recall | 37.22% |
| Single-client P95 gateway overhead | 46.3 ms |
| Eight-client P95 gateway overhead | 213.7 ms |
| Sixteen-client P95 gateway overhead | 456.1 ms |
| Concurrent inference speedup | 1.11–1.34× |
| Final Docker idle memory | 590.5 MiB |
| Automated tests | 113 passed |

These are historical measurements from the documented environment. Reproduce the relevant baseline before comparing new results.

## 3. P0 — Improve Hybrid Privacy Detection

### 3.1 Consistent Text Normalization

Improve the normalization pipeline so deterministic recognizers and contextual NER can benefit from normalized input.

Support:

- Unicode NFKC normalization.
- Zero-width character handling.
- Full-width characters.
- Combining characters.
- Unusual whitespace.
- Inconsistent separators.
- Supported obfuscated email and numeric formats.

Maintain accurate mappings between normalized and original character offsets.

Evaluate both original and normalized representations where beneficial. Merge detection evidence without losing original entity categories.

Do not blindly remove whitespace or punctuation because this may alter meaning, damage entity boundaries or produce false positives.

Benchmark the additional processing cost introduced by normalization.

### 3.2 Improve Credential Detection

Prioritize API keys, passwords, access tokens and other technical secrets.

Implement or improve:

- Provider-specific credential patterns.
- Authorization header recognition.
- Bearer token recognition.
- JSON credential field recognition.
- Environment variable assignment detection.
- Configuration-file credential detection.
- Quoted credential values.
- Credentials containing punctuation.
- Multiline credential formats where supported.

Distinguish the sensitive value from its surrounding field name whenever possible.

Preserve category-specific policy enforcement when Horizon produces broader labels such as SECRET.

Use synthetic credential fixtures exclusively.

Do not classify every long alphanumeric string as a credential. Include negative examples to control false positives.

### 3.3 Improve Financial Identifier Detection

Improve payment card recognition using:

- Offset-safe normalization.
- Supported separator variations.
- Unicode digit normalization where appropriate.
- Luhn checksum validation.
- Context-aware recognition.
- Accurate entity boundaries.

Evaluate against ordinary numeric identifiers, dates, order numbers and other negative examples.

### 3.4 Improve Names, Addresses and Phone Numbers

Analyze the existing false negatives and improve detection for:

- International names appearing in English text.
- Misspelled names.
- Mixed capitalization.
- Unusual phone number formatting.
- International dialing prefixes.
- Address variations.
- Entities near punctuation and formatting boundaries.

Do not replace Horizon solely because of failures on synthetic examples. Determine whether preprocessing, threshold adjustment or complementary recognizers can resolve the issue.

### 3.5 Improve Structured and Conversation-Level Detection

Investigate sensitive information distributed across multiple messages and structured text.

Support appropriate detection in:

- JSON strings.
- Application logs.
- Key-value records.
- Configuration snippets.
- Conversation histories.

If conversation-level scanning is introduced, maintain message-aware offset mappings so detections are correctly applied to their original messages.

Avoid accidentally creating sensitive entities by concatenating unrelated text.

### 3.6 Improve Entity Category Mapping

Review Horizon's native labels, deterministic recognizer labels and canonical policy categories.

Improve:

- Category normalization.
- Credential classification.
- Exact span boundaries.
- Overlapping entity handling.
- Preservation of stricter privacy actions.

Do not manipulate category mappings merely to increase evaluation scores. Each mapping must have a defensible semantic meaning.

## 4. P0 — Re-evaluate Privacy Detection

Use the existing Phase 1 benchmark datasets for regression comparison.

Because the Phase 1 held-out results have already informed development decisions, do not treat that dataset as an untouched independent final evaluation set.

Create a fresh evaluation dataset containing:

- New synthetic identities.
- Independently authored text where feasible.
- New formatting variations.
- Challenging credential examples.
- Financial identifiers.
- Negative examples.
- New scenario families.

Keep calibration and final evaluation datasets separate.

Compare:

1. Phase 1 hybrid pipeline.
2. Improved hybrid pipeline.
3. Improved pipeline without normalization.
4. Improved pipeline without additional recognizers.

Measure:

- Character-level precision, recall and F1.
- Typed exact-match precision and recall.
- Per-category coverage.
- Request-level residual leakage.
- Over-redaction.
- False positives on negative samples.
- Detection latency.

Perform threshold calibration using the calibration split only.

Report the original regression dataset and fresh evaluation dataset separately.

Do not modify evaluation annotations to conceal detection failures.

## 5. P0 — Profile Local Inference Performance

Identify the actual sources of latency before introducing optimizations.

Profile:

- Horizon tokenization.
- Horizon ONNX inference.
- Overlapping window construction.
- Window output decoding.
- Entity span merging.
- Tamarillo tokenization and inference.
- Deterministic recognizers.
- Text normalization.
- Native executor queue waiting.
- Privacy preparation.
- Switchyard model selection.

Distinguish actual computation time from queue waiting and synchronization overhead.

Measure short and long inputs separately.

The Phase 1 report indicates that Horizon and native executor contention are the main bottlenecks. Verify this through profiling rather than assuming it remains true.

## 6. P1 — Optimize Horizon Inference

### 6.1 Investigate Window Batching

The current implementation processes overlapping token windows for long inputs.

Investigate batching multiple windows into a single ONNX inference operation where the model supports it.

Verify:

- ONNX input shape compatibility.
- Dynamic batch support.
- Padding behavior.
- Attention masks.
- Offset preservation.
- Window boundary coverage.
- Output equivalence.
- Peak memory usage.

Compare sequential window processing against batched window processing.

If batching is unsupported or increases memory consumption excessively, document the limitation and retain the safer implementation.

### 6.2 Investigate ONNX Runtime Optimization

Evaluate supported ONNX Runtime settings:

- Graph optimization levels.
- Intra-op thread allocation.
- Inter-op thread allocation.
- CPU execution configuration.
- Session warm-up.
- Memory allocation behavior.

The existing models are already quantized. Additional quantization experiments are optional and should only be attempted if compatible artifacts and an accuracy-preserving process are available.

Do not sacrifice privacy detection accuracy for lower latency.

### 6.3 Reduce Redundant Computation

Identify unnecessary:

- Tokenization.
- Text copying.
- Normalization.
- Regex compilation.
- Model input construction.
- Entity span processing.

Reuse immutable intermediate results within the same request when safe.

Do not introduce persistent raw-prompt caching or shared sensitive-data caches.

## 7. P1 — Improve Concurrent Resource Management

Evaluate executor and ONNX settings under realistic multi-client workloads, not just individual inference pairs.

Investigate:

- Separate versus shared executor configurations