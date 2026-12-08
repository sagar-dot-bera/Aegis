"""Validate the ONNX interface expected by the built-in adapters."""

from typing import Any


def validate_onnx_contract(session: Any, output_rank: int, labels: int) -> None:
    inputs = session.get_inputs()
    if {item.name for item in inputs} != {"input_ids", "attention_mask"} or len(
        inputs
    ) != 2:
        raise ValueError("Unsupported ONNX inputs")
    if any(item.type != "tensor(int64)" or len(item.shape) != 2 for item in inputs):
        raise ValueError("Unsupported ONNX input signature")
    outputs = session.get_outputs()
    if len(outputs) != 1:
        raise ValueError("Unsupported ONNX outputs")
    output = outputs[0]
    if (
        output.name != "logits"
        or output.type != "tensor(float)"
        or len(output.shape) != output_rank
        or output.shape[-1] != labels
    ):
        raise ValueError("Unsupported ONNX output signature")
