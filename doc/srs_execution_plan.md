# SRS gap execution plan

1. Complete operational visibility: routing latency, explicit cost units and estimates, and privacy-safe audit outcomes and retention.
2. Harden routing, vault isolation, streaming cancellation and provider failure behavior with focused tests.
3. Expand contract and capability validation and verify supported clients and provider adapters.
4. Extend offline evaluation for privacy and routing, then measure against representative datasets and baselines.
5. Run the complete quality suite and deployment checks; document remaining acceptance evidence and limitations.

Progress: configurable audit retention, fixed routing and outcome events, aggregate routing timing, opt-in streaming usage and cost estimates are implemented. Configurable retries and process-local circuits are disabled by default. Router-selected model subsets retain other authorized candidates for fallback. Offline tools compare classifier tiers and paired cost/quality outcomes. Broader verification, representative evaluation and deployment acceptance remain open.

Acceptance measurements require representative datasets, reference hardware and, for live provider checks, credentials. Do not treat synthetic tests as evidence of production accuracy or cost savings.
