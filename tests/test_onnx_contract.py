from types import SimpleNamespace

import pytest

from aegis.adapters.onnx_contract import validate_onnx_contract


def test_contract_rejects_wrong_inputs_and_outputs() -> None:
    def node(name, kind, shape):
        return SimpleNamespace(name=name, type=kind, shape=shape)

    inputs = [
        node("input_ids", "tensor(int64)", ["batch", "seq"]),
        node("attention_mask", "tensor(int64)", ["batch", "seq"]),
    ]
    output = node("logits", "tensor(float)", ["batch", 3])
    session = SimpleNamespace(get_inputs=lambda: inputs, get_outputs=lambda: [output])
    validate_onnx_contract(session, 2, 3)
    output.shape = ["batch", 2]
    with pytest.raises(ValueError, match="output signature"):
        validate_onnx_contract(session, 2, 3)
    output.shape = ["batch", 3]
    inputs[0].type = "tensor(float)"
    with pytest.raises(ValueError, match="input signature"):
        validate_onnx_contract(session, 2, 3)
