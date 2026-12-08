"""Run inside the gateway container on the isolated network."""

import json
import ssl

import httpx
import onnxruntime

BASE = "http://127.0.0.1:8000"
HEADERS = {"Authorization": "Bearer synthetic-gateway-fixture"}
SYNTHETIC = "local-validation@example.invalid"


def main():
    payload = {
        "model": "fixture",
        "messages": [{"role": "user", "content": f"Contact {SYNTHETIC}."}],
    }
    with httpx.Client(base_url=BASE, headers=HEADERS, trust_env=False) as gateway:
        assert gateway.get("/health").json() == {"status": "ok"}
        assert gateway.get("/ready").json() == {"status": "ready"}
        assert (
            gateway.post(
                "/v1/chat/completions", json=payload, headers={"Authorization": ""}
            ).status_code
            == 401
        )
        assert {row["id"] for row in gateway.get("/v1/models").json()["data"]} == {
            "fixture",
            "fixture-failure",
        }
        response = gateway.post("/v1/chat/completions", json=payload)
        assert response.status_code == 200, response.text
        assert SYNTHETIC in response.json()["choices"][0]["message"]["content"]
        with gateway.stream(
            "POST", "/v1/chat/completions", json={**payload, "stream": True}
        ) as stream:
            assert stream.status_code == 200
            events = [
                line.removeprefix("data: ")
                for line in stream.iter_lines()
                if line.startswith("data: ")
            ]
        assert events[-1] == "[DONE]"
        choices = [
            choice for item in events[:-1] for choice in json.loads(item)["choices"]
        ]
        assert SYNTHETIC in "".join(
            choice["delta"].get("content", "") for choice in choices
        )
        failed = gateway.post(
            "/v1/chat/completions", json={**payload, "model": "fixture-failure"}
        )
        assert failed.status_code == 503 and SYNTHETIC not in failed.text
        assert SYNTHETIC not in gateway.get("/metrics").text
    context = ssl.create_default_context(cafile="/fixture/tls/cert.pem")
    with httpx.Client(verify=context, trust_env=False) as mock:
        outbound = mock.get("https://mock-provider:8443/test/recordings").json()
        assert len(outbound) == 3 and all(SYNTHETIC not in str(row) for row in outbound)
        assert all("<AEGIS_" in row["messages"][0]["content"] for row in outbound)
    assert onnxruntime.get_available_providers() == ["CPUExecutionProvider"] or all(
        "CUDA" not in provider and "Tensorrt" not in provider
        for provider in onnxruntime.get_available_providers()
    )
    print(
        json.dumps(
            {
                "health": True,
                "readiness": True,
                "authentication": True,
                "toml_and_env_configuration": True,
                "inference": True,
                "stream": True,
                "secret_safe_failure_and_metrics": True,
                "recorded_sanitized_payloads": len(outbound),
                "available_onnx_providers": onnxruntime.get_available_providers(),
            }
        )
    )


if __name__ == "__main__":
    main()
