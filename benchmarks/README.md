# Aegis Phase 1 offline validation

See the [consolidated report](../doc/OFFLINE_VALIDATION_REPORT.md) and [dataset provenance](datasets/PROVENANCE.md). Run commands from the repository root. Model and dependency setup may access registries; analysis and load tests make no external inference calls. The load runner binds both services to loopback and trusts only its ephemeral mock certificate. The container probe uses an internal-only network with no published ports.

## Build the datasets and run the experiments

```sh
uv sync --locked
uv pip install -r benchmarks/requirements.txt
uv run --no-sync python scripts/download_model.py

uv run --no-sync python -m benchmarks.datasets.privacy.prepare benchmarks/datasets/privacy/generated.json
uv run --no-sync python -m benchmarks.datasets.routing.prepare benchmarks/datasets/routing/generated.json
uv run --no-sync python -m scripts.evaluate_detection --phase1 benchmarks/datasets/privacy/generated.json benchmarks/results/privacy.json
uv run --no-sync python -m scripts.evaluate_routing --phase1 benchmarks/datasets/routing/generated.json benchmarks/results/classifier.json
```

Run the following five commands serially, with background CPU work stopped. Default repetitions are 100 at 32 tokens, then 25, 16, 10, 6, 6, and 3 at 128, 256, 512, 1,024, 2,048 and 3,072 tokens respectively. Use `--runs 100` to increase every workload if practical. Latency summaries use linear-interpolated percentiles. CPU percent can exceed 100% because it is expressed as the equivalent of one busy logical core. RSS sampling is not a kernel high-water mark.

```sh
uv run --no-sync python -m scripts.benchmark_local_models --phase1 benchmarks/results/concurrency-2-1.json --workers 2 --threads 1
uv run --no-sync python -m scripts.benchmark_local_models --phase1 benchmarks/results/concurrency-2-2.json --workers 2 --threads 2
uv run --no-sync python -m scripts.benchmark_local_models --phase1 benchmarks/results/concurrency-2-4.json --workers 2 --threads 4
uv run --no-sync python -m scripts.benchmark_local_models --phase1 benchmarks/results/concurrency-4-1.json --workers 4 --threads 1
uv run --no-sync python -m scripts.benchmark_local_models --phase1 benchmarks/results/concurrency-4-2.json --workers 4 --threads 2

uv run --no-sync python -m benchmarks.runners.gateway_load_test benchmarks/results/gateway.json --seconds 8
```

The load and Docker runners need OpenSSL (on Windows the runner also knows the standard Git for Windows installation path). The gateway includes the production HTTP/authentication path, native model adapters, privacy processing, context-aware provider selection, Switchyard and the real HTTP provider adapter. The protocol-compatible provider returns fixed text, optionally echoes sanitized fixture content, and supports simulated delay, token counts, status errors and stream interruption. Recording is off when benchmarking and on for deterministic verification. Do not point this runner at anything other than its fixture.

```sh
docker build -t aegis:offline-validation .
uv run --no-sync python -m benchmarks.runners.docker_eval benchmarks/results/docker.json
```

## Checks, evidence and charts

```sh
uv run --no-sync ruff check .
uv run --no-sync ruff format --check .
uv run --no-sync mypy src
uv run --no-sync pytest tests benchmarks/tests --junitxml=benchmarks/results/tests.xml
uv run --no-sync python -m benchmarks.runners.plot_results benchmarks/results benchmarks/results/charts
uv run --no-sync python -m benchmarks.runners.archive_results benchmarks/results
```

The benchmarks keep raw sample-level inference timings, class distributions, span coordinates, selected decisions, resource samples and named configurations. The compressed [measurement archive](results/measurements.zip) can be extracted into the results directory to regenerate charts without the model artifacts. Synthetic corpora are not committed as large generated JSON files; regenerate them with the preparation commands above and match the SHA-256 entries in the results. Nothing in the simulation measures upstream model quality, real inference spend, or provider-specific routing success.

## Phase 1.5: reproduce the optimization evaluation

See the [Phase 1.5 report](../doc/PHASE_1_5_VALIDATION_REPORT.md) and [raw archive](results/phase15-measurements.zip). Keep the Phase 1 archive separate. Run these commands after the setup above; use the same machine, and serialize performance experiments. The original baseline must use the immutable Phase 1 source, **not** the updated recognizers. From PowerShell:

```powershell
$baseline = 'benchmarks/.mypy_cache/phase15'
New-Item -ItemType Directory -Force $baseline | Out-Null
git archive --format=zip -o benchmarks/.mypy_cache/phase15-source.zip 7ac78e7 src
Expand-Archive -LiteralPath benchmarks/.mypy_cache/phase15-source.zip -DestinationPath $baseline -Force

uv run --no-sync python -m benchmarks.datasets.privacy.prepare_phase15 benchmarks/datasets/privacy/phase15.json
$previousPythonPath = $env:PYTHONPATH
$env:PYTHONPATH = (Resolve-Path "$baseline/src").Path
uv run --no-sync python -m benchmarks.runners.privacy_eval benchmarks/datasets/privacy/generated.json benchmarks/results/phase15-baseline-privacy.json
uv run --no-sync python -m benchmarks.runners.privacy_phase15 benchmarks/datasets/privacy/generated.json benchmarks/datasets/privacy/phase15.json benchmarks/results/phase15-privacy-original.json --baseline
uv run --no-sync python -m benchmarks.runners.gateway_load_test benchmarks/results/phase15-baseline-gateway.json --seconds 8
uv run --no-sync python -m benchmarks.runners.gateway_load_test benchmarks/results/phase15-baseline-mixed.json --seconds 6 --mixed --clients 1 4 8 16 32
uv run --no-sync python -m benchmarks.runners.profile_local benchmarks/results/phase15-profile-baseline.json
uv run --no-sync python -m benchmarks.runners.profile_local benchmarks/results/phase15-batch.json --batch --short-runs 8 --long-runs 4
foreach ($graph in @('disable','basic','extended')) {
    uv run --no-sync python -m benchmarks.runners.profile_local "benchmarks/results/phase15-ort-$graph.json" --graph $graph --short-runs 10 --long-runs 3
}
uv run --no-sync python -m benchmarks.runners.profile_local benchmarks/results/phase15-ort-inter2.json --threads 2 --inter 2 --short-runs 10 --long-runs 3
uv run --no-sync python -m benchmarks.runners.profile_local benchmarks/results/phase15-ort-no-arena.json --no-arena --no-memory-pattern --short-runs 10 --long-runs 3
$env:PYTHONPATH = $previousPythonPath

uv run --no-sync python -m benchmarks.runners.privacy_phase15 benchmarks/datasets/privacy/generated.json benchmarks/datasets/privacy/phase15.json benchmarks/results/phase15-privacy-improved.json
uv run --no-sync python -m benchmarks.runners.profile_local benchmarks/results/phase15-profile-improved.json
uv run --no-sync python -m benchmarks.runners.gateway_load_test benchmarks/results/phase15-improved-reference.json --seconds 8
```

Repeat the command below once per configuration, replacing `NAME` with the result name and `OPTIONS` with exactly the arguments shown in the table. The mixed workload inserts a second message on one in six requests, while holding TLS, mock delay, gateway admission, total pending jobs and client schedule fixed.

```sh
uv run --no-sync python -m benchmarks.runners.gateway_load_test benchmarks/results/phase15-NAME.json --seconds 6 --mixed --clients 1 4 8 16 32 OPTIONS
```

| NAME | OPTIONS |
|---|---|
| shared2 | `--workers 2` |
| split2 | `--workers 2 --classifier-workers 1` |
| shared4 | `--workers 4` |
| split4 | `--workers 4 --classifier-workers 1` |
| shared4threads2 | `--workers 4 --privacy-threads 2 --classifier-threads 2` |

```sh
uv run --no-sync ruff check .
uv run --no-sync ruff format --check .
uv run --no-sync mypy src
uv run --no-sync pytest tests benchmarks/tests --junitxml=benchmarks/results/phase15-tests.xml
docker build -t aegis:phase15-validation .
uv run --no-sync python -m benchmarks.runners.docker_eval benchmarks/results/phase15-docker.json --image aegis:phase15-validation
uv run --no-sync python -m benchmarks.runners.archive_results benchmarks/results --phase15
```
