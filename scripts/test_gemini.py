"""Run an interactive Gemini test through a temporary local Aegis gateway."""

import argparse
import getpass
import os
import secrets

from dotenv import load_dotenv
from fastapi.testclient import TestClient
from pydantic import SecretStr

from aegis.adapters.http import ProviderConfig, Settings, create_app
from aegis.domain.contracts import PrivacyAction


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="gemini-2.5-flash")
    args = parser.parse_args()
    gemini_key = os.environ.get("GEMINI_API_KEY") or getpass.getpass("Gemini API key: ")
    if not gemini_key.strip():
        parser.error("A Gemini API key is required")
    client_key = secrets.token_urlsafe(32)
    settings = Settings(
        api_key=SecretStr(client_key),
        routing_strategy="lowest_cost",
        privacy_action=PrivacyAction.REDACT,
        allowed_destinations=frozenset({"google"}),
        providers=(
            ProviderConfig(
                kind="gemini",
                alias="gemini",
                destination="google",
                provider_model=args.model,
                api_key=SecretStr(gemini_key),
            ),
        ),
    )
    print("Starting local gateway and loading privacy model...")
    with TestClient(create_app(settings)) as client:
        if client.get("/ready").status_code != 200:
            raise SystemExit("Gateway is not ready. Check the local model files.")
        print(
            "Ready. Enter a prompt, or press Enter to quit. Prompts go to Google after redaction."
        )
        while prompt := input("You: ").strip():
            response = client.post(
                "/v1/inference",
                headers={"Authorization": f"Bearer {client_key}"},
                json={
                    "model": "gemini",
                    "messages": [{"role": "user", "content": prompt}],
                },
            )
            if response.is_success:
                print("Gemini:", response.json()["content"])
            else:
                print(f"Request failed ({response.status_code}): {response.text}")


if __name__ == "__main__":
    main()
