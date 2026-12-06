import asyncio
from decimal import Decimal

from aegis.adapters.detection import PatternDetector
from aegis.adapters.switchyard_router import SwitchyardRouter
from aegis.adapters.vault import MemoryVault
from aegis.application.guarded_execution import GuardedExecutor
from aegis.application.parallel_analysis import ParallelAnalysis
from aegis.application.privacy import PrivacyProcessor, Rule, combine_rules
from aegis.application.routing import (
    ModelRegistry,
    ProviderUnavailable,
    RegisteredModel,
    RoutingService,
)
from aegis.domain.contracts import (
    InferenceRequest,
    InferenceResponse,
    Message,
    PrivacyAction,
    RequestContext,
)


def test_native_switchyard_routes_classifier_score() -> None:
    async def run() -> None:
        router = SwitchyardRouter(0.3)
        request = InferenceRequest("auto", (Message("user", "hello"),))
        assert (await router.order(request, 0.1, ("e",), ("c",)))[0] == "e"
        assert (await router.order(request, 0.9, ("e",), ("c",)))[0] == "c"
        assert (await router.order(request, None, ("e",), ("c",)))[0] == "c"
        assert await router.order(request, 0.9, (), ("c",)) == ("c",)

    asyncio.run(run())


def test_router_preference_keeps_authorized_fallbacks() -> None:
    class Classifier:
        async def classify(self, text: str) -> float:
            return 0.5

    class Router:
        async def order(self, request, score, efficient, capable):
            return (efficient[0],)

    class Provider:
        def __init__(self, fail: bool) -> None:
            self.fail = fail
            self.calls = 0

        async def infer(self, request):
            self.calls += 1
            if self.fail:
                raise ProviderUnavailable()
            return InferenceResponse(request.model, "ok")

    async def run() -> None:
        vault = MemoryVault()
        privacy = PrivacyProcessor((PatternDetector(),), vault)
        first, second, forbidden = Provider(True), Provider(False), Provider(False)
        models = tuple(
            RegisteredModel("auto", name, name, Decimal(price), Decimal(0), provider)
            for name, price, provider in (
                ("first", 1, first),
                ("second", 2, second),
                ("forbidden", 0, forbidden),
            )
        )
        service = RoutingService(
            ModelRegistry(models),
            GuardedExecutor(privacy, vault),
            analysis=ParallelAnalysis(privacy, Classifier()),
            tier_router=Router(),
        )
        policy = combine_rules(
            (Rule(PrivacyAction.REDACT, frozenset({"first", "second"})),), frozenset()
        )
        result = await service.infer(
            RequestContext("r", "app"),
            InferenceRequest("auto", (Message("user", "hello"),)),
            policy,
        )
        assert result.content == "ok"
        assert (first.calls, second.calls, forbidden.calls) == (1, 1, 0)

    asyncio.run(run())


def test_routing_uses_score_after_privacy_and_excludes_unauthorized() -> None:
    class Classifier:
        async def classify(self, text: str) -> float:
            return 0.9

    class Provider:
        def __init__(self) -> None:
            self.requests: list[InferenceRequest] = []

        async def infer(self, request: InferenceRequest) -> InferenceResponse:
            self.requests.append(request)
            return InferenceResponse(request.model, "ok")

    async def run() -> None:
        vault = MemoryVault()
        privacy = PrivacyProcessor((PatternDetector(),), vault)
        fast, strong, forbidden = Provider(), Provider(), Provider()
        registry = ModelRegistry(
            (
                RegisteredModel(
                    "auto", "fast", "f", Decimal(1), Decimal(1), fast, "efficient"
                ),  # type: ignore[arg-type]
                RegisteredModel(
                    "auto", "strong", "s", Decimal(2), Decimal(2), strong, "capable"
                ),  # type: ignore[arg-type]
                RegisteredModel(
                    "auto",
                    "forbidden",
                    "x",
                    Decimal(0),
                    Decimal(0),
                    forbidden,
                    "capable",
                ),  # type: ignore[arg-type]
            )
        )
        service = RoutingService(
            registry,
            GuardedExecutor(privacy, vault),
            analysis=ParallelAnalysis(privacy, Classifier()),
            tier_router=SwitchyardRouter(),
        )
        policy = combine_rules(
            (Rule(PrivacyAction.REDACT, frozenset({"fast", "strong"})),), frozenset()
        )
        response = await service.infer(
            RequestContext("r", "app"),
            InferenceRequest("auto", (Message("user", "alice@example.com"),)),
            policy,
        )
        assert response.content == "ok"
        assert len(strong.requests) == 1
        assert "alice@example.com" not in strong.requests[0].messages[0].content
        assert not fast.requests and not forbidden.requests

    asyncio.run(run())
