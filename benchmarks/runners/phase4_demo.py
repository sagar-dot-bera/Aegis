"""Run one deterministic SDK → AIR → privacy/routing → mock → SDK exchange."""

import asyncio

import httpx
from openai import AsyncOpenAI
from pydantic import SecretStr

from aegis.adapters.detection import PatternDetector
from aegis.adapters.http import ProviderConfig, Settings, create_app
from aegis.adapters.local_models import LocalModelRegistry
from aegis.application.parallel_analysis import ComplexityDistribution
from benchmarks.mocks.protocol_provider import RecordingProvider
from benchmarks.runners.phase2_live import PLACEHOLDER

ADDRESS = "fixture@example.invalid"


class FixtureClassifier:
    async def classify(self, text):
        return (await self.classify_distribution(text)).strong

    async def classify_distribution(self, text):
        assert ADDRESS in text
        return ComplexityDistribution(0.05, 0.15, 0.80)


async def run():
    mock = RecordingProvider()

    async def echo(request):
        assert ADDRESS.encode() not in request.content
        (placeholder,) = PLACEHOLDER.findall(request.content.decode())
        mock.text = f"Contact: {placeholder}"
        return await mock.handle(request)

    providers = tuple(
        ProviderConfig(
            kind="openai_compatible",
            alias="demo",
            tier=tier,
            provider_model=f"mock-{tier}",
            destination="fixture",
            api_key=SecretStr("mock-provider-only"),
            base_url="https://mock.invalid/v1",
        )
        for tier in ("efficient", "capable")
    )
    app = create_app(
        Settings(
            api_key=SecretStr("demo-client-only"),
            allowed_destinations={"fixture"},
            routing_strategy="threshold",
            privacy_action="tokenize",
            providers=providers,
            audit_db=None,
        ),
        LocalModelRegistry(
            {"horizon": lambda _: PatternDetector()},
            {"tamarillo": lambda _: FixtureClassifier()},
        ),
        provider_transport=httpx.MockTransport(echo),
    )
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app)) as http,
        AsyncOpenAI(
            api_key="demo-client-only",
            base_url="http://gateway.test/v1",
            http_client=http,
        ) as sdk,
    ):
        response = await sdk.chat.completions.create(
            model="demo",
            messages=[{"role": "user", "content": f"Repeat the contact {ADDRESS}."}],
        )
    (record,) = mock.calls
    assert record[1]["model"] == "mock-efficient"
    assert response.choices[0].message.content == f"Contact: {ADDRESS}"
    print("Synthetic email tokenized; the recording mock received only a placeholder.")
    print(
        "Fixture difficulty 0.125 selected mock-efficient from the approved candidates."
    )
    print(
        f"The OpenAI SDK received the reconstructed response: {response.choices[0].message.content}"
    )
    print("No external inference calls.")


if __name__ == "__main__":
    asyncio.run(run())
