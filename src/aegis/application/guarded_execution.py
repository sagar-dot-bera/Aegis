"""Privacy boundary for provider calls; routing may only choose permitted destinations."""

import asyncio
from collections.abc import AsyncGenerator
from contextlib import aclosing, asynccontextmanager, suppress
from dataclasses import replace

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
from aegis.application.timing import measure
from aegis.domain.contracts import (
    ContentBlock,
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

    @asynccontextmanager
    async def _validated_payload(
        self,
        context: RequestContext,
        request: InferenceRequest | PreparedInferenceRequest,
        policy: EffectivePolicy,
    ) -> AsyncGenerator[PreparedInferenceRequest]:
        # Routing owns prepared mappings across retries. A direct, raw invocation
        # owns the mappings it creates and must clear them on every exit.
        try:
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
                raise PrivacyError(
                    "Prepared request does not match authorization context"
                )
            yield prepared
        finally:
            if isinstance(request, InferenceRequest):
                await self.clear_request(context)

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
        *,
        provider_model: str | None = None,
    ) -> InferenceResponse:
        async with self._validated_payload(context, request, policy) as prepared:
            if prepared.request.stream:
                raise PrivacyError("Streaming execution is not yet supported")
            authorize_destination(policy, destination)
            if destination not in prepared.allowed_destinations:
                raise PrivacyError("Destination is not authorized by prepared policy")
            await self._record(context, "outbound_attempt")
            try:
                payload = (
                    replace(prepared.request, model=provider_model)
                    if provider_model is not None
                    else prepared.request
                )
                result = await provider.infer(payload)
            except asyncio.CancelledError:
                with suppress(PrivacyError):
                    await self._record(context, "outbound_cancelled")
                raise
            except Exception:
                await self._record(context, "outbound_failure")
                raise
            await self._record(context, "outbound_success")
            with measure("reconstruction_ms"):
                if result.blocks:
                    restored_blocks = []
                    for block in result.blocks:
                        restored_blocks.append(
                            ContentBlock(
                                await restore_response(context, block.text, self._vault)
                            )
                        )
                    return replace(
                        result,
                        blocks=tuple(restored_blocks),
                        content="".join(block.text for block in restored_blocks),
                    )
                restored = await restore_response(context, result.content, self._vault)
            return replace(result, content=restored)

    async def stream(
        self,
        context: RequestContext,
        request: InferenceRequest | PreparedInferenceRequest,
        policy: EffectivePolicy,
        destination: str,
        provider: Provider,
        *,
        provider_model: str | None = None,
    ) -> AsyncGenerator[StreamEvent]:
        async with self._validated_payload(context, request, policy) as prepared:
            authorize_destination(policy, destination)
            if destination not in prepared.allowed_destinations:
                raise PrivacyError("Destination is not authorized by prepared policy")
            await self._record(context, "outbound_attempt")
            reconstructor: StreamReconstructor | None = None
            block = 0
            explicit_blocks = False
            completed = False
            try:
                payload = (
                    replace(prepared.request, model=provider_model)
                    if provider_model is not None
                    else prepared.request
                )
                async with aclosing(provider.stream(payload)) as events:
                    async for event in events:
                        if event.kind == "content_block_start":
                            if reconstructor is not None or event.block_index != block:
                                raise PrivacyError(
                                    "Invalid provider content block start"
                                )
                            explicit_blocks = True
                            reconstructor = StreamReconstructor(context, self._vault)
                            yield event
                        elif event.kind == "content":
                            if (
                                event.block_index != block
                                or explicit_blocks
                                and reconstructor is None
                            ):
                                raise PrivacyError(
                                    "Invalid provider content block delta"
                                )
                            if reconstructor is None:
                                reconstructor = StreamReconstructor(
                                    context, self._vault
                                )
                            with measure("reconstruction_ms"):
                                content = await reconstructor.push(event.content)
                            if content:
                                yield replace(event, content=content)
                        elif event.kind == "content_block_end":
                            if (
                                not explicit_blocks
                                or reconstructor is None
                                or event.block_index != block
                            ):
                                raise PrivacyError("Invalid provider content block end")
                            with measure("reconstruction_ms"):
                                tail = await reconstructor.finish()
                            if tail:
                                yield StreamEvent("content", tail, block_index=block)
                            reconstructor = None
                            block += 1
                            yield event
                        elif event.kind == "done":
                            if explicit_blocks and reconstructor is not None:
                                raise PrivacyError("Unclosed provider content block")
                            if reconstructor is not None:
                                with measure("reconstruction_ms"):
                                    content = await reconstructor.finish()
                                if content:
                                    yield StreamEvent(
                                        "content", content, block_index=block
                                    )
                            await self._record(context, "outbound_success")
                            completed = True
                            yield event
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
