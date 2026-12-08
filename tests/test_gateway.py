from fastapi.testclient import TestClient
from pydantic import SecretStr

from aegis.adapters.http import Settings, create_app


def test_http_provider_pipeline(monkeypatch, tmp_path) -> None:
    import json
    import sqlite3

    import httpx

    from aegis.adapters import http
    from aegis.adapters.detection import PatternDetector
    from aegis.adapters.http import ProviderConfig
    from aegis.domain.contracts import PrivacyAction

    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        assert b"alice@example.com" not in request.content
        assert b"[REDACTED]" in request.content
        if json.loads(request.content)["stream"]:
            return httpx.Response(
                200,
                text='data: {"choices":[{"index":0,"delta":{"content":"ok"},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n',
            )
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    class Classifier:
        def __init__(self, *args):
            pass

        async def classify(self, text):
            return 0.2

    original_client = httpx.AsyncClient
    monkeypatch.setattr(http, "HorizonDetector", lambda *args: PatternDetector())
    monkeypatch.setattr(http, "TamarilloClassifier", Classifier)
    monkeypatch.setattr(
        http.httpx,
        "AsyncClient",
        lambda: original_client(transport=httpx.MockTransport(handler)),
    )
    settings = Settings(
        api_key=SecretStr("secret"),
        audit_db=tmp_path / "audit.sqlite",
        privacy_action=PrivacyAction.REDACT,
        allowed_destinations=frozenset({"approved"}),
        providers=(
            ProviderConfig(
                alias="auto",
                destination="approved",
                provider_model="upstream",
                base_url="https://provider.example/v1",
                api_key=SecretStr("provider-key"),
                streaming=True,
            ),
        ),
    )
    with TestClient(create_app(settings)) as client:
        assert client.get("/ready").status_code == 200
        headers = {"Authorization": "Bearer secret"}
        payload = {
            "model": "auto",
            "messages": [{"role": "user", "content": "alice@example.com"}],
        }
        response = client.post("/v1/chat/completions", headers=headers, json=payload)
        assert response.status_code == 200
        assert response.json()["choices"][0]["message"]["content"] == "ok"
        assert response.json()["model"] == "auto"
        assert len(calls) == 1
        neutral = client.post("/v1/inference", headers=headers, json=payload)
        assert neutral.status_code == 200
        assert neutral.json()["content"] == "ok"
        assert len(calls) == 2
        payload["stream"] = True
        streamed = client.post("/v1/inference", headers=headers, json=payload)
        assert streamed.status_code == 200
        assert '"content": "ok"' in streamed.text and '"type": "done"' in streamed.text
        streamed = client.post("/v1/chat/completions", headers=headers, json=payload)
        assert streamed.status_code == 200
        assert '"content": "ok"' in streamed.text and "data: [DONE]" in streamed.text
        assert len(calls) == 4
        assert client.get("/metrics").status_code == 401
        metrics = client.get("/metrics", headers=headers)
        assert 'aegis_inference_requests_total{outcome="success"} 4' in metrics.text
        assert "aegis_routing_decisions_total 4" in metrics.text
        assert "aegis_routing_duration_seconds_total " in metrics.text
        assert "alice@example.com" not in metrics.text
        assert "provider-key" not in metrics.text
        with sqlite3.connect(settings.audit_db) as connection:
            records = connection.execute(
                "SELECT request_id, event FROM audit_events"
            ).fetchall()
        assert len(records) == 12
        assert sum(event == "outbound_attempt" for _, event in records) == 4
        assert sum(event == "outbound_success" for _, event in records) == 4
        assert sum(event.startswith("routing_") for _, event in records) == 4
        assert "alice@example.com" not in repr(records)


def test_health_and_readiness() -> None:
    with TestClient(create_app(Settings(api_key=SecretStr("secret")))) as client:
        assert client.get("/health").status_code == 200
        assert client.get("/ready").status_code == 503


def test_unavailable_configured_audit_fails_readiness(tmp_path, monkeypatch) -> None:
    from aegis.adapters import http
    from aegis.adapters.detection import PatternDetector
    from aegis.adapters.http import ProviderConfig

    monkeypatch.setattr(http, "HorizonDetector", lambda *args: PatternDetector())
    settings = Settings(
        api_key=SecretStr("secret"),
        audit_db=tmp_path / "missing" / "audit.sqlite",
        routing_strategy="lowest_cost",
        providers=(
            ProviderConfig(
                alias="m",
                destination="d",
                provider_model="m",
                base_url="https://example.com",
                api_key=SecretStr("key"),
            ),
        ),
    )
    with TestClient(create_app(settings)) as client:
        assert client.get("/ready").status_code == 503
        assert client.get("/ready").json()["error"]["code"] == "audit_unavailable"
        response = client.post(
            "/v1/inference",
            headers={"Authorization": "Bearer secret"},
            json={"model": "m", "messages": [{"role": "user", "content": "hello"}]},
        )
        assert response.status_code == 503


def test_readiness_reports_safe_model_failure_code(tmp_path) -> None:
    settings = Settings(
        api_key=SecretStr("secret"),
        model_dir=tmp_path / "private-path",
        routing_strategy="lowest_cost",
    )
    with TestClient(create_app(settings)) as client:
        response = client.get("/ready")
        assert response.status_code == 503
        assert response.json()["error"]["code"] == "privacy_model_unavailable"
        assert "private-path" not in response.text


def test_inference_is_closed_and_rejects_invalid_input() -> None:
    with TestClient(create_app(Settings(api_key=SecretStr("secret")))) as client:
        payload = {"model": "test", "messages": [{"role": "user", "content": "hello"}]}
        assert client.post("/v1/inference", json=payload).status_code == 401
        headers = {"Authorization": "Bearer secret"}
        response = client.post("/v1/inference", headers=headers, json=payload)
        assert response.status_code in (403, 503)
        assert response.headers["x-request-id"]
        payload["secret"] = "sensitive value"
        invalid = client.post("/v1/inference", headers=headers, json=payload)
        assert invalid.status_code == 422
        assert "sensitive value" not in invalid.text


def test_missing_key_never_authenticates() -> None:
    with TestClient(create_app(Settings(api_key=None))) as client:
        assert (
            client.post(
                "/v1/inference", headers={"Authorization": "Bearer "}, json={}
            ).status_code
            == 401
        )


def test_rate_limit_is_shared_between_inference_endpoints_and_requires_auth() -> None:
    settings = Settings(
        api_key=SecretStr("secret"), requests_per_minute=1, providers=()
    )
    payload = {"model": "test", "messages": [{"role": "user", "content": "hello"}]}
    with TestClient(create_app(settings)) as client:
        assert client.post("/v1/inference", json=payload).status_code == 401
        headers = {"Authorization": "Bearer secret"}
        assert (
            client.post("/v1/inference", headers=headers, json=payload).status_code
            == 503
        )
        assert (
            client.post(
                "/v1/chat/completions", headers=headers, json=payload
            ).status_code
            == 429
        )


def test_model_listing_requires_auth_and_filters_destinations() -> None:
    from aegis.adapters.http import ProviderConfig
    from aegis.domain.contracts import PrivacyAction

    def provider(alias: str, destination: str) -> ProviderConfig:
        return ProviderConfig(
            alias=alias,
            destination=destination,
            provider_model="m",
            base_url="https://example.com/v1",
            api_key=SecretStr("k"),
        )

    settings = Settings(
        api_key=SecretStr("secret"),
        privacy_action=PrivacyAction.LOCAL_ONLY,
        allowed_destinations=frozenset({"private", "cloud"}),
        private_destinations=frozenset({"private"}),
        providers=(
            provider("local", "private"),
            provider("local", "private"),
            provider("cloud", "cloud"),
        ),
    )
    with TestClient(create_app(settings)) as client:
        assert client.get("/v1/models").status_code == 401
        response = client.get("/v1/models", headers={"Authorization": "Bearer secret"})
        assert [item["id"] for item in response.json()["data"]] == ["local"]


def test_openai_compatible_endpoint_rejects_unsupported_fields() -> None:
    with TestClient(create_app(Settings(api_key=SecretStr("secret")))) as client:
        headers = {"Authorization": "Bearer secret"}
        payload = {
            "model": "test",
            "messages": [{"role": "user", "content": "hello"}],
            "tools": [],
        }
        assert (
            client.post(
                "/v1/chat/completions", headers=headers, json=payload
            ).status_code
            == 422
        )
        oversized = {
            "model": "test",
            "messages": [{"role": "user", "content": "x" * 100_001}],
        }
        assert (
            client.post("/v1/inference", headers=headers, json=oversized).status_code
            == 422
        )


def test_http_stream_restores_tokenized_content(monkeypatch) -> None:
    import json

    import httpx

    from aegis.adapters import http
    from aegis.adapters.detection import PatternDetector
    from aegis.adapters.http import ProviderConfig
    from aegis.domain.contracts import PrivacyAction

    def handler(request):
        message = json.loads(request.content)["messages"][0]["content"]
        assert "alice@example.com" not in message
        events = [
            {"choices": [{"delta": {"content": part}}]}
            for part in (message[:10], message[10:])
        ]
        events.append({"choices": [{"delta": {}, "finish_reason": "stop"}]})
        return httpx.Response(
            200,
            text="".join(f"data: {json.dumps(event)}\n\n" for event in events)
            + "data: [DONE]\n\n",
        )

    class Classifier:
        def __init__(self, *args):
            pass

        async def classify(self, text):
            return 0.2

    original_client = httpx.AsyncClient
    monkeypatch.setattr(http, "HorizonDetector", lambda *args: PatternDetector())
    monkeypatch.setattr(http, "TamarilloClassifier", Classifier)
    monkeypatch.setattr(
        http.httpx,
        "AsyncClient",
        lambda: original_client(transport=httpx.MockTransport(handler)),
    )
    settings = Settings(
        api_key=SecretStr("secret"),
        privacy_action=PrivacyAction.TOKENIZE,
        allowed_destinations=frozenset({"approved"}),
        providers=(
            ProviderConfig(
                alias="auto",
                destination="approved",
                provider_model="m",
                base_url="https://example.com/v1",
                api_key=SecretStr("key"),
                streaming=True,
            ),
        ),
    )
    with TestClient(create_app(settings)) as client:
        response = client.post(
            "/v1/inference",
            headers={"Authorization": "Bearer secret"},
            json={
                "model": "auto",
                "messages": [{"role": "user", "content": "alice@example.com"}],
                "stream": True,
            },
        )
        assert response.status_code == 200
        assert "alice@example.com" in response.text
        assert '"type": "done"' in response.text


def test_lowest_cost_routing_does_not_load_classifier(monkeypatch) -> None:
    from aegis.adapters import http
    from aegis.adapters.detection import PatternDetector
    from aegis.adapters.http import ProviderConfig
    from aegis.domain.contracts import PrivacyAction

    def unexpected(*args):
        raise AssertionError("classifier must not load")

    monkeypatch.setattr(http, "HorizonDetector", lambda *args: PatternDetector())
    monkeypatch.setattr(http, "TamarilloClassifier", unexpected)
    settings = Settings(
        api_key=SecretStr("secret"),
        routing_strategy="lowest_cost",
        privacy_action=PrivacyAction.REDACT,
        allowed_destinations=frozenset({"approved"}),
        providers=(
            ProviderConfig(
                alias="auto",
                destination="approved",
                provider_model="m",
                base_url="https://example.com/v1",
                api_key=SecretStr("key"),
            ),
        ),
    )
    with TestClient(create_app(settings)) as client:
        assert client.get("/ready").status_code == 200


def test_explicit_sensitivity_restricts_outbound_destinations(monkeypatch) -> None:
    import httpx

    from aegis.adapters import http
    from aegis.adapters.detection import PatternDetector
    from aegis.adapters.http import ProviderConfig
    from aegis.domain.contracts import PrivacyAction

    calls = []

    def handler(request):
        calls.append(request.url.host)
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    original = httpx.AsyncClient
    monkeypatch.setattr(http, "HorizonDetector", lambda *args: PatternDetector())
    monkeypatch.setattr(
        http.httpx,
        "AsyncClient",
        lambda: original(transport=httpx.MockTransport(handler)),
    )
    providers = tuple(
        ProviderConfig(
            alias="m",
            destination=name,
            provider_model="m",
            base_url=f"https://{name}.example/v1",
            api_key=SecretStr("key"),
            input_price=price,
        )
        for name, price in (("cloud", 0), ("local", 1))
    )
    settings = Settings(
        api_key=SecretStr("client"),
        routing_strategy="lowest_cost",
        privacy_action=PrivacyAction.ALLOW,
        allowed_destinations=frozenset({"local", "cloud"}),
        private_destinations=frozenset({"local"}),
        providers=providers,
    )
    with TestClient(create_app(settings)) as client:
        payload = {
            "model": "m",
            "messages": [{"role": "user", "content": "unmarked trade secret"}],
            "sensitivity": "confidential",
        }
        headers = {"Authorization": "Bearer client"}
        assert (
            client.post("/v1/inference", headers=headers, json=payload).status_code
            == 200
        )
        assert calls == ["local.example"]
        payload["sensitivity"] = "restricted"
        assert (
            client.post("/v1/inference", headers=headers, json=payload).status_code
            == 403
        )
        assert calls == ["local.example"]
