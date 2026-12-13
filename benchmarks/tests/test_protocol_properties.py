"""Generated AIR round trips through each native wire format."""

import json

from hypothesis import given, settings
from hypothesis import strategies as st

from aegis.adapters.inbound import InboundRegistry
from aegis.adapters.native_providers import NativeProvider
from aegis.adapters.openai_provider import OpenAICompatibleProvider
from aegis.domain.contracts import ContentBlock, InferenceRequest, Message

TEXT = st.text(
    alphabet=st.characters(blacklist_categories=("Cs", "Cc")), min_size=1, max_size=30
)
BLOCKS = st.lists(TEXT, min_size=2, max_size=4)
INBOUND = InboundRegistry()


@settings(max_examples=60, derandomize=True, database=None)
@given(
    protocol=st.sampled_from(("openai", "anthropic", "gemini")),
    texts=st.lists(BLOCKS, min_size=2, max_size=6),
    temperature=st.one_of(st.none(), st.sampled_from([0.0, 0.5, 1.0])),
    top_p=st.one_of(st.none(), st.sampled_from([0.0, 0.25, 1.0])),
    stops=st.lists(TEXT, max_size=4),
    stream=st.booleans(),
)
def test_generated_native_round_trip(
    protocol, texts, temperature, top_p, stops, stream
):
    messages = tuple(
        Message(
            "system" if index == 0 else "user" if index % 2 else "assistant",
            blocks=tuple(ContentBlock(text) for text in blocks),
        )
        for index, blocks in enumerate(texts)
    )
    air = InferenceRequest(
        "fixture", messages, stream, 32, temperature, top_p, tuple(stops)
    )
    # Serializers do not send here; no network or provider credentials are needed.
    client = None
    if protocol == "openai":
        adapter = OpenAICompatibleProvider("https://fixture.invalid/v1", "key", client)
        payload = adapter._payload(air, stream=stream)
    else:
        adapter = NativeProvider(protocol, "key", client)
        payload = adapter._payload(air)
    wire = json.loads(json.dumps(payload, ensure_ascii=False))
    assert INBOUND.normalize(protocol, wire, air.model, stream).request == air


@settings(max_examples=40, derandomize=True, database=None)
@given(source=st.dictionaries(st.sampled_from(("user", "model")), TEXT, min_size=1))
def test_generated_role_map_preserves_list_order(source):
    from aegis.adapters.translation import MappingEngine

    rules = {
        "mapped": {
            "type": "list",
            "path": "nested.roles",
            "required": True,
            "handler": "enum_list",
            "values": source,
        }
    }
    keys = list(source) * 3
    assert MappingEngine(rules).extract(
        {"nested": {"roles": keys}}, reject_unknown=True
    ) == {"mapped": [source[key] for key in keys]}
