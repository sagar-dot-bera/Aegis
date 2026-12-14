# Contextual privacy validation

Contextual detection complements per-message Horizon, Presidio and deterministic
recognizers. It normalizes candidate boundary text, projects detections into
original message offsets, and merges overlapping evidence before policy
enforcement. The gateway still sanitizes the original content blocks and applies
the strictest action across linked fragments. It does not concatenate a whole
conversation. The shipped opt-in boundary is still 160 characters per side.

The Phase 2 split-email fixture contains `mailbox@`, an assistant `Noted.`, and an
explicit `The second half is …` continuation. The Phase 4 fix crosses that neutral
acknowledgement **only** with an explicit next-user continuation. An ordinary
topic change after the acknowledgement is not joined. The detector also handles
a normalized full-width at sign at the start of an explicit continuation.

| Pipeline / boundary | Character precision | Character recall | Exact spans found / 47 | False-positive characters | Whole fragments still visible |
|---|---:|---:|---:|---:|---:|
| Isolated (Phase 3-equivalent; Phase 4 without context) | 88.37% | 18.16% | 3 | 20 | 29 |
| 64 chars | 89.37% | 83.39% | 32 | 83 | 0 |
| 160 chars | 90.92% | 99.28% | 33 | 83 | 0 |
| 320 chars | 90.98% | 100.00% | 34 | 83 | 0 |

At 160 characters the historical split email went from **7/23** to **23/23**
detected sensitive characters, with seven false-positive characters in that
fixture. Whole-fragment exposure alone is insufficient: six sensitive
characters remained outside the 160-character slice in a synthetic overlength
email-like stress case. 320 eliminated that miss here, but the corpus is too
small to justify widening production defaults. Typed exact-span recall at 160
was 33/47; character recall does not imply exact offsets or type correctness
when per-message recognizers cover overlapping text.

The contextual pass added zero Horizon calls (72 in each arm). Its median
measured contribution at 160 characters was 0.19 ms per request. The 34 cases
include deliberately misleading patterns. Over-redaction increased in absolute
terms, so contextual detection remains opt-in; it is not a universal
data-loss-prevention guarantee. See [privacy results](../benchmarks/results/phase4/privacy.json).

## Universal sensitivity

`X-Aegis-Sensitivity` is consumed at ingress, not forwarded. Restrictions from
deployment, header and supported body settings combine monotonically. The mock
matrix exercises OpenAI, Anthropic, Gemini, and canonical ingress: restricted
requests and confidential requests with no private authorized destination produce
zero upstream attempts; duplicates and unknown values are rejected. Prepared
payload integrity, request-scoped vault isolation, and guarded streaming and
fallback tests remain part of release validation.
