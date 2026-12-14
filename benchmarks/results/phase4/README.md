# Phase 4 evidence and reproduction

Local measurements are CPU-only. Upstream calls in the mock protocol/demo/load
experiments are recorded in process. The live Gemini smoke uses a separate
checkpoint and sends only synthetic content. Historical provider data is
read-only. Environment records are embedded in
the experimental JSON, including model artifact hashes. Local process timings
are workstation measurements (other validation processes could overlap);
they are not latency promises for production.

## Source and artifacts

- [Historical complexity generator](../../datasets/routing/prepare.py):
  132 calibration and 385 historical held-out prompts, unchanged.
- [Fresh complexity generator](../../datasets/routing/phase4.py):
  261 distinct English, Hindi, Gujarati and mixed-language prompts from
  30 authored templates, with correlated variants. The exact canonical
  UTF-8 generated datasets were checked against the
  [frozen manifest](../../datasets/routing/phase4.sha256.json) before measurement.
  Threshold selection saw only historical calibration, never fresh predictions.
  The fresh scenarios use new task templates and entities; broad categories
  such as code or summarization necessarily overlap. English labels and the
  multilingual exploratory labels were assigned by task rubric, not inferred
  from model output. No independent human review was available.
- Label rubric: easy is direct recall or one-step extraction/classification;
  moderate is bounded transformation or multi-constraint explanation;
  hard requires nontrivial reasoning, proof, concurrency diagnosis or
  design. Ambiguous code explanation is moderate when it has a single bounded
  language-semantics issue; context-dependent repair/proof requiring earlier
  artifacts is hard. Length and language alone are not labels. Repeated text
  is used intentionally for controlled truncation cases, not as a claim about
  naturally distributed documents. Family and language slices are descriptive.
- [Privacy generator](../../datasets/privacy/phase4.py) and
  [privacy manifest](../../datasets/privacy/phase4.sha256.json):
  34 synthetic unit scenarios with explicit character offsets and types,
  including the unchanged Phase 2 split-email input, continuation near misses,
  overlaps, split phone/credential/account fixtures, and boundary stress (including
  overlength email-like strings). No real PII or credentials.
- [Calibration](calibration.json) contains every grid point; [complexity](complexity.json)
  contains the confusion matrices, ablations, slices, approximation errors and
  per-input-variant CPU measurements. [Compressed per-prompt records](complexity-rows.json.gz)
  separate prediction records from policy decisions joined by case ID, cohort,
  and arm/variant. Skipped latency is null, not simulated. ONNX calls avoided by
  bypass are counterfactual counts from replay; HTTP telemetry is measured
  independently by the load runner. R8's one-candidate synthetic mix is a
  constrained fixture, not a routing quality comparison under equal availability.
- [Privacy](privacy.json) and [cache](cache.json) are measured with the pinned
  Horizon/Presidio pipeline. The isolated arm matches the Phase 3 detector and
  is also Phase 4 without context/cache. [Load P0](load-phase3.json) runs the actual
  archived Phase 3 source; [P0/P1–P9](load-phase4.json) use current source.
- [Tokens](tokens.json) and [paired outcomes](paired-outcomes.json) keep offline
  analyses separate from historical provider measurements. [Live results](live.json)
  and [pre-fix diagnostics](live-before-fix.json) document the native Gemini smoke.
  [Tests](tests.json) and [SDK matrix](compatibility.json) record the local release gate.

Charts: [confusion matrices](charts/complexity-confusion.png),
[routing trade-offs](charts/complexity-tradeoffs.png),
[recall and task/language slices](charts/complexity-slices.png),
[privacy and caching](charts/privacy-and-cache.png),
[gateway load](charts/gateway-load.png), and
[historical cost and usage](charts/historical-cost-and-usage.png).

## Commands

Run from the repository root with the pinned model directories already
available (see the root quick start). Use a different output directory for
reproductions to preserve the committed evidence. The cohort runner's
`--freeze` option is for authoring a new manifest; leave it off for replay.

```bash
uv sync --locked --dev --group sdk
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked mypy src
uv run --locked --group sdk --with-requirements benchmarks/requirements.txt pytest tests benchmarks/tests --junitxml=phase4-junit.xml
uv run --locked --group sdk --with-requirements benchmarks/requirements.txt python -m benchmarks.runners.phase4_complexity --manifest benchmarks/datasets/routing/phase4.sha256.json --output phase4-run
uv run --locked --group sdk --with-requirements benchmarks/requirements.txt python -m benchmarks.runners.phase4_privacy --manifest benchmarks/datasets/privacy/phase4.sha256.json --output phase4-run
mkdir phase4-baseline
git archive --format=tar --output=phase3-src.tar 9bcfae7 src
tar -xf phase3-src.tar -C phase4-baseline
uv run --locked --group sdk --with-requirements benchmarks/requirements.txt python -m benchmarks.runners.phase4_load --baseline-src phase4-baseline/src --output phase4-run/load-phase3.json
uv run --locked --group sdk --with-requirements benchmarks/requirements.txt python -m benchmarks.runners.phase4_load --output phase4-run/load-phase4.json
uv run --locked --group sdk --with-requirements benchmarks/requirements.txt python -m benchmarks.runners.phase4_evidence --output phase4-run --junit phase4-junit.xml
uv run --locked --with-requirements benchmarks/requirements.txt python -m benchmarks.runners.phase4_charts phase4-run
uv run --locked --group sdk python -m benchmarks.runners.phase4_demo
```

Live Gemini smoke (opt in only for a verified free-tier project at the stated
quota). The runner reads the local Gemini key and records no credentials or
response text. Reuse the local ledger for the same cohort to prevent duplicate
generation. The optional `--prior-ledger` selects the distinct post-fix fixture
and counts the original cohort against the same limits.

```bash
uv run --locked --group sdk python -m benchmarks.runners.phase4_live --confirmed-free-tier --output phase4-live.json
```
