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
