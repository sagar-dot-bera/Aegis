import pytest

from aegis.adapters.http import FileSettings


def test_file_configuration_and_environment_precedence(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("AEGIS_CONFIG_FILE", raising=False)
    monkeypatch.delenv("AEGIS_API_KEY", raising=False)
    monkeypatch.delenv("AEGIS_PROVIDERS", raising=False)
    monkeypatch.setenv("CLIENT_SECRET", "client-key")
    monkeypatch.setenv("PROVIDER_SECRET", "provider-key")
    (tmp_path / "aegis.toml").write_text(
        'api_key_env = "CLIENT_SECRET"\n'
        'privacy_action = "redact"\n'
        'allowed_destinations = ["google"]\n'
        '[[providers]]\nkind = "gemini"\nalias = "g"\n'
        'destination = "google"\nprovider_model = "m"\n'
        'api_key_env = "PROVIDER_SECRET"\n',
        encoding="utf-8",
    )
    settings = FileSettings(_env_file=None)
    assert settings.api_key.get_secret_value() == "client-key"
    assert settings.providers[0].api_key.get_secret_value() == "provider-key"
    assert settings.allowed_destinations == frozenset({"google"})
    monkeypatch.setenv("AEGIS_API_KEY", "override")
    monkeypatch.delenv("CLIENT_SECRET")
    assert FileSettings(_env_file=None).api_key.get_secret_value() == "override"


def test_file_rejects_missing_secrets_and_unknown_fields(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("AEGIS_CONFIG_FILE", raising=False)
    monkeypatch.delenv("AEGIS_API_KEY", raising=False)
    monkeypatch.delenv("MISSING_SECRET", raising=False)
    path = tmp_path / "aegis.toml"
    path.write_text('api_key_env = "MISSING_SECRET"\n', encoding="utf-8")
    with pytest.raises(ValueError, match="MISSING_SECRET"):
        FileSettings(_env_file=None)
    path.write_text('privacy_acton = "redact"\n', encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown"):
        FileSettings(_env_file=None)
    monkeypatch.setenv("AEGIS_CONFIG_FILE", str(tmp_path / "missing.toml"))
    with pytest.raises(ValueError, match="Cannot read"):
        FileSettings(_env_file=None)


def test_direct_keys_and_provider_override(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("AEGIS_CONFIG_FILE", raising=False)
    monkeypatch.delenv("AEGIS_API_KEY", raising=False)
    monkeypatch.setenv("AEGIS_PROVIDERS", "[]")
    (tmp_path / "aegis.toml").write_text(
        'api_key = "direct-key"\n[[providers]]\napi_key_env = "NOT_SET"\n',
        encoding="utf-8",
    )
    settings = FileSettings(_env_file=None)
    assert settings.api_key.get_secret_value() == "direct-key"
    assert settings.providers == ()
