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
    policy_fingerprint,
    restore_response,
)
from aegis.application.stream_reconstruction import StreamReconstructor
from aegis.domain.contracts import (
    InferenceRequest,
    InferenceResponse,
    PreparedInferenceRequest,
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

    async def prepare(
        self,
        context: RequestContext,
        request: InferenceRequest,
        policy: EffectivePolicy,
    ) -> PreparedInferenceRequest:
        return await self._processor.prepare(context, request, policy)

    async def _validated_payload(
        self,
        context: RequestContext,
        request: InferenceRequest | PreparedInferenceRequest,
        policy: EffectivePolicy,
    ) -> PreparedInferenceRequest:
        # Raw requests remain supported for direct/legacy callers, but normal
        # routing passes the single prepared payload through every retry.
        prepared = (
            await self.prepare(context, request, policy)
            if isinstance(request, InferenceRequest)
            else request
        )
        if (
            prepared.context != context
            or prepared.policy_fingerprint != policy_fingerprint(policy)
            or not self._processor.validate(prepared)
        ):
            raise PrivacyError("Prepared request does not match authorization context")
        return prepared

    async def _record(self, context: RequestContext, event: str) -> None:
        if self._audit is not None:
            try:
                await self._audit.record(context.request_id, event)
            except Exception:  # noqa: BLE001 - audit failures must fail closed
                raise PrivacyError("Audit recording failed") from None

    async def record_routing(self, context: RequestContext, reason: str) -> None:
        await self._record(context, reason)

    async def clear_request(self, context: RequestContext) -> None:
        clear = getattr(self._vault, "clear", None)
        if clear is not None:
            await clear(context)

    async def execute(
        self,
        context: RequestContext,
        request: InferenceRequest | PreparedInferenceRequest,
        policy: EffectivePolicy,
        destination: str,
        provider: Provider,
    ) -> InferenceResponse:
        prepared = await self._validated_payload(context, request, policy)
        if prepared.request.stream:
            raise PrivacyError("Streaming execution is not yet supported")
        authorize_destination(policy, destination)
        if destination not in prepared.allowed_destinations:
            raise PrivacyError("Destination is not authorized by prepared policy")
        await self._record(context, "outbound_attempt")
        try:
            result = await provider.infer(prepared.request)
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
        request: InferenceRequest | PreparedInferenceRequest,
        policy: EffectivePolicy,
        destination: str,
        provider: Provider,
    ) -> AsyncGenerator[StreamEvent]:
        prepared = await self._validated_payload(context, request, policy)
        authorize_destination(policy, destination)
        if destination not in prepared.allowed_destinations:
            raise PrivacyError("Destination is not authorized by prepared policy")
        await self._record(context, "outbound_attempt")
        reconstructor = StreamReconstructor(context, self._vault)
        completed = False
        try:
            async with aclosing(provider.stream(prepared.request)) as events:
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
