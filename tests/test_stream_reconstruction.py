import asyncio

import pytest

from aegis.adapters.vault import MemoryVault
from aegis.application.stream_reconstruction import StreamReconstructor
from aegis.domain.contracts import RequestContext


def test_every_split_and_request_isolation() -> None:
    async def run() -> None:
        vault = MemoryVault()
        owner = RequestContext("request", "app", "user", "session")
        token = await vault.store(owner, "alice@example.com")
        for position in range(len(token) + 1):
            stream = StreamReconstructor(owner, vault)
            result = await stream.push("before " + token[:position])
            result += await stream.push(token[position:] + " after")
            result += await stream.finish()
            assert result == "before alice@example.com after"
        stream = StreamReconstructor(
            RequestContext("other", "app", "user", "session"), vault
        )
        assert await stream.push(token) + await stream.finish() == token

    asyncio.run(run())


def test_partial_and_malformed_tokens_are_preserved() -> None:
    async def run() -> None:
        stream = StreamReconstructor(RequestContext("r", "a"), MemoryVault())
        assert await stream.push("x<AEGIS_") == "x"
        assert await stream.push("not-hex") == "<AEGIS_not-hex"
        assert await stream.push("<AEG") == ""
        assert await stream.finish() == "<AEG"
        with pytest.raises(RuntimeError):
            await stream.push("more")

    asyncio.run(run())
