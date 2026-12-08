"""Exercise arbitrary chunking of the same authorized synthetic response."""

import asyncio
from itertools import pairwise

from hypothesis import given, settings
from hypothesis import strategies as st

from aegis.adapters.vault import MemoryVault
from aegis.application.stream_reconstruction import StreamReconstructor
from aegis.domain.contracts import RequestContext


@settings(max_examples=100, derandomize=True, database=None)
@given(st.lists(st.integers(min_value=0, max_value=128), min_size=0, max_size=24))
def test_stream_chunking_is_lossless_and_scoped(cuts):
    async def run():
        vault = MemoryVault()
        owner = RequestContext("a", "app")
        other = RequestContext("b", "app")
        a, b = await asyncio.gather(
            vault.store(owner, "fixture A"), vault.store(other, "fixture B")
        )
        text = f"Start {a} then {b} end"
        points = [0, *sorted({cut for cut in cuts if cut < len(text)}), len(text)]
        chunks = [text[left:right] for left, right in pairwise(points)]

        async def restore(context):
            stream = StreamReconstructor(context, vault)
            return (
                "".join([await stream.push(chunk) for chunk in chunks])
                + await stream.finish()
            )

        restored_a, restored_b = await asyncio.gather(restore(owner), restore(other))
        assert restored_a == f"Start fixture A then {b} end"
        assert restored_b == f"Start {a} then fixture B end"

    asyncio.run(run())
