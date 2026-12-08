"""Exercise the built Aegis image on an internal-only Docker network."""

import argparse
import json
import subprocess
import tempfile
import time
import uuid
from pathlib import Path

from benchmarks.runners.common import write_json
from benchmarks.runners.local_tls import generate


def docker(*args):
    return subprocess.run(
        ["docker", *args], check=True, capture_output=True, text=True
    ).stdout.strip()


def memory(container):
    return json.loads(
        docker("stats", "--no-stream", "--format", "{{json .}}", container)
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--image", default="aegis:offline-validation")
    args = parser.parse_args()

    suffix = uuid.uuid4().hex[:10]
    network, mock, gateway = (
        f"aegis-offline-{role}-{suffix}" for role in ("net", "mock", "gateway")
    )
    benchmarks = Path("benchmarks").resolve()
    with tempfile.TemporaryDirectory(prefix="docker-fixture-", dir=benchmarks) as tmp:
        tls = Path(tmp)
        generate(tls)
        # Both containers use the same image dependencies; only the gateway starts Aegis.
        volume = f"type=bind,src={benchmarks},dst=/fixture/benchmarks,readonly"
        cert_mount = f"type=bind,src={tls},dst=/fixture/tls,readonly"
        docker("network", "create", "--internal", network)
        try:
            assert json.loads(docker("network", "inspect", network))[0]["Internal"]
            docker(
                "run",
                "-d",
                "--pull=never",
                "--name",
                mock,
                "--network",
                network,
                "--network-alias",
                "mock-provider",
                "--mount",
                volume,
                "--mount",
                cert_mount,
                args.image,
                "/app/.venv/bin/python",
                "/fixture/benchmarks/mocks/provider.py",
                "--host",
                "0.0.0.0",
                "--cert",
                "/fixture/tls/cert.pem",
                "--key",
                "/fixture/tls/key.pem",
                "--record",
            )
            docker(
                "run",
                "-d",
                "--pull=never",
                "--name",
                gateway,
                "--network",
                network,
                "--mount",
                volume,
                "--mount",
                cert_mount,
                "-e",
                "AEGIS_CONFIG_FILE=/fixture/benchmarks/configs/docker-fixture.toml",
                "-e",
                "OFFLINE_FIXTURE_GATEWAY_KEY=synthetic-gateway-fixture",
                "-e",
                "OFFLINE_FIXTURE_PROVIDER_KEY=synthetic-provider-fixture",
                "-e",
                "SSL_CERT_FILE=/fixture/tls/cert.pem",
                "-e",
                "NO_PROXY=mock-provider,127.0.0.1",
                args.image,
            )
            info = json.loads(docker("inspect", gateway))[0]
            assert set(info["NetworkSettings"]["Networks"]) == {network}
            assert not any((info["NetworkSettings"]["Ports"] or {}).values())
            deadline = time.monotonic() + 75
            while True:
                try:
                    docker(
                        "exec",
                        gateway,
                        "/app/.venv/bin/python",
                        "-c",
                        "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/ready', timeout=2)",
                    )
                    break
                except subprocess.CalledProcessError as exc:
                    if time.monotonic() >= deadline:
                        raise RuntimeError(
                            "Container never became ready: " + exc.stderr
                        ) from exc
                    if (
                        docker("inspect", "--format", "{{.State.Running}}", gateway)
                        != "true"
                    ):
                        raise RuntimeError(docker("logs", gateway)) from exc
                    time.sleep(0.5)
            idle = memory(gateway)
            probe = json.loads(
                docker(
                    "exec",
                    gateway,
                    "/app/.venv/bin/python",
                    "/fixture/benchmarks/runners/docker_probe.py",
                )
            )
            after = memory(gateway)
            docker("stop", "--time", "20", gateway)
            terminated = subprocess.run(
                ["docker", "logs", gateway], check=True, capture_output=True, text=True
            )
            logs = terminated.stdout + terminated.stderr
            exit_code = int(
                docker("inspect", "--format", "{{.State.ExitCode}}", gateway)
            )
            assert exit_code != 137 and "Application shutdown complete" in logs
            assert all(
                secret not in logs
                for secret in (
                    "synthetic-gateway-fixture",
                    "synthetic-provider-fixture",
                    "local-validation@example.invalid",
                )
            )
            digest = docker("image", "inspect", "--format", "{{.Id}}", args.image)
            write_json(
                args.output,
                {
                    "image": args.image,
                    "image_id": digest,
                    "internal_network": True,
                    "ports_published": False,
                    "probe": probe,
                    "idle_cgroup_sample": idle,
                    "post_probe_cgroup_sample": after,
                    "graceful_shutdown": True,
                    "exit_code": exit_code,
                    "secret_safe_logs": True,
                },
            )
            print("Offline Docker probe passed")
        finally:
            for name in (gateway, mock):
                subprocess.run(
                    ["docker", "rm", "-f", name], capture_output=True, check=False
                )
            docker("network", "rm", network)


if __name__ == "__main__":
    main()
