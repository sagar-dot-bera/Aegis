"""Interfaces implemented by infrastructure adapters in later phases."""

from collections.abc import AsyncGenerator
from typing import Protocol

from aegis.domain.contracts import (
    EntitySpan,
    InferenceRequest,
    InferenceResponse,
    ModelMetadata,
    PolicyDecision,
    RequestContext,
    StreamEvent,
)


class AnalysisOverloaded(RuntimeError):
    """Local analysis admission is full."""


class Detector(Protocol):
    async def detect(self, text: str) -> tuple[EntitySpan, ...]: ...


class PolicyEngine(Protocol):
    async def evaluate(
        self, context: RequestContext, request: InferenceRequest
    ) -> PolicyDecision: ...


class EntityVault(Protocol):
    async def store(self, context: RequestContext, value: str) -> str: ...
    async def restore(
        self, context: RequestContext, placeholder: str
    ) -> str | None: ...


class Classifier(Protocol):
    async def classify(self, request: InferenceRequest) -> str: ...


class Router(Protocol):
    async def select(
        self, request: InferenceRequest, policy: PolicyDecision
    ) -> ModelMetadata: ...


class Provider(Protocol):
    async def infer(self, request: InferenceRequest) -> InferenceResponse: ...
    def stream(self, request: InferenceRequest) -> AsyncGenerator[StreamEvent]: ...


class AuditStore(Protocol):
    async def record(self, request_id: str, event: str) -> None: ...


class InboundTranslator(Protocol):
    def translate(self, payload: object) -> InferenceRequest: ...
