"""Privacy boundary for provider calls; routing may only choose permitted destinations."""

import asyncio
from collections.abc import AsyncGenerator
from contextlib import aclosing, suppress

from aegis.application.ports import AuditStore, EntityVault, Provider
from aegis.application.privacy import (
    EffectivePolicy,
    PrivacyError,
    PrivacyProcessor,
    authorize_destination,
    restore_response,
)
from aegis.application.stream_reconstruction import StreamReconstructor
from aegis.domain.contracts import (
    InferenceRequest,
    InferenceResponse,
    RequestContext,
    StreamEvent,
)


class GuardedExecutor:
    def __init__(
        self,
        processor: PrivacyProcessor,
        vault: EntityVault,
        audit: AuditStore | None = None,
    ) -> None:
        self._processor = processor
        self._vault = vault
        self._audit = audit

    async def _authorize_attempt(
        self, context: RequestContext, policy: EffectivePolicy, destination: str
    ) -> None:
        authorize_destination(policy, destination)
        await self._record(context, "outbound_attempt")

    async def _record(self, context: RequestContext, event: str) -> None:
        if self._audit is not None:
            try:
                await self._audit.record(context.request_id, event)
            except Exception:  # noqa: BLE001 - audit failures must fail closed
                raise PrivacyError("Audit recording failed") from None

    async def record_routing(self, context: RequestContext, reason: str) -> None:
        await self._record(context, reason)

    async def execute(
        self,
        context: RequestContext,
        request: InferenceRequest,
        policy: EffectivePolicy,
        destination: str,
        provider: Provider,
    ) -> InferenceResponse:
        if request.stream:
            raise PrivacyError("Streaming execution is not yet supported")
        sanitized = await self._processor.sanitize(context, request, policy)
        await self._authorize_attempt(context, policy, destination)
        try:
            result = await provider.infer(sanitized)
        except asyncio.CancelledError:
            with suppress(PrivacyError):
                await self._record(context, "outbound_cancelled")
            raise
        except Exception:
            await self._record(context, "outbound_failure")
            raise
        await self._record(context, "outbound_success")
        restored = await restore_response(context, result.content, self._vault)
        return InferenceResponse(result.model, restored, result.usage)

    async def stream(
        self,
        context: RequestContext,
        request: InferenceRequest,
        policy: EffectivePolicy,
        destination: str,
        provider: Provider,
    ) -> AsyncGenerator[StreamEvent]:
        sanitized = await self._processor.sanitize(context, request, policy)
        await self._authorize_attempt(context, policy, destination)
        reconstructor = StreamReconstructor(context, self._vault)
        completed = False
        try:
            async with aclosing(provider.stream(sanitized)) as events:
                async for event in events:
                    if event.kind == "content":
                        content = await reconstructor.push(event.content)
                        if content:
                            yield StreamEvent("content", content)
                    elif event.kind == "done":
                        content = await reconstructor.finish()
                        if content:
                            yield StreamEvent("content", content)
                        await self._record(context, "outbound_success")
                        completed = True
                        yield StreamEvent("done", usage=event.usage)
                        return
                    else:
                        raise PrivacyError("Unsupported stream event")
            raise PrivacyError("Incomplete provider stream")
        except (asyncio.CancelledError, GeneratorExit):
            if not completed:
                with suppress(PrivacyError):
                    await self._record(context, "outbound_cancelled")
            raise
        except Exception:
            await self._record(context, "outbound_failure")
            raise
