import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from aegis.adapters.detection import PatternDetector
from aegis.adapters.http import ProviderConfig, Settings, create_app
from aegis.adapters.local_models import LocalModelOptions, LocalModelRegistry
from aegis.adapters.model_manifest import load_manifest


def test_registry_rejects_unknown_adapter() -> None:
    with ThreadPoolExecutor(max_workers=1) as executor:
        registry = LocalModelRegistry({}, {})
        with pytest.raises(ValueError, match="Unsupported"):
            registry.detector("unknown", LocalModelOptions(Path("."), executor, 1))


def test_application_uses_configured_detector_factory() -> None:
    paths = []

    def create_detector(options):
        paths.append(options.path)
        return PatternDetector()

    registry = LocalModelRegistry({"custom": create_detector}, {})
    settings = Settings(
        api_key=SecretStr("client"),
        routing_strategy="lowest_cost",
        privacy_model_adapter="custom",
        model_dir=Path("custom-model"),
        providers=(
            ProviderConfig(
                alias="m",
                destination="d",
                provider_model="m",
                base_url="https://example.com/v1",
                api_key=SecretStr("key"),
            ),
        ),
    )
    with TestClient(create_app(settings, registry)) as client:
        assert client.get("/ready").status_code == 200
    assert paths == [Path("custom-model")]


def test_manifest_verifies_artifacts_and_rejects_tampering(tmp_path) -> None:
    model = tmp_path / "model.onnx"
    tokenizer = tmp_path / "tokenizer.json"
    model.write_bytes(b"model")
    tokenizer.write_bytes(b"tokenizer")
    manifest = {
        "adapter": "custom",
        "model_id": "test",
        "revision": "pinned-revision",
        "license": "test-license",
        "attribution": "test author",
        "model": model.name,
        "tokenizer": tokenizer.name,
        "artifacts": {
            model.name: hashlib.sha256(model.read_bytes()).hexdigest(),
            tokenizer.name: hashlib.sha256(tokenizer.read_bytes()).hexdigest(),
        },
        "labels": {"0": "O"},
        "inputs": ["input_ids"],
        "outputs": ["logits"],
        "context_limit": 512,
    }
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    assert load_manifest(path, tmp_path, "custom").model_id == "test"
    with pytest.raises(ValueError, match="adapter"):
        load_manifest(path, tmp_path, "other")
    model.write_bytes(b"tampered")
    with pytest.raises(ValueError, match="checksum"):
        load_manifest(path, tmp_path, "custom")
