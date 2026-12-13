"""Request-local token estimates for context admission and approximate ranking."""

import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Protocol

from aegis.application.timing import measure
from aegis.domain.contracts import InferenceRequest

_FRAMING = {"openai_compatible": 8, "gemini": 8, "anthropic": 12, "gemini_native": 12}
_EXPLICIT_LENGTH = re.compile(
    r"\b(\d{1,4})\s*(words?|tokens?|items?|bullets?)\b", re.IGNORECASE
)


@dataclass(frozen=True, slots=True)
class TokenEstimate:
    content_tokens: int
    overhead: int
    method: str
    exact: bool
    context_tokens: int

    @property
    def cost_tokens(self) -> int:
        return self.content_tokens + self.overhead


class TokenEstimator(Protocol):
    def estimate_input(
        self, request: InferenceRequest, protocol: str, tokenizer: str | None
    ) -> TokenEstimate: ...


class LocalTokenEstimator:
    def __init__(self, tokenizers: Mapping[str, Callable[[str], int]]) -> None:
        self._tokenizers = dict(tokenizers)

    def estimate_input(
        self, request: InferenceRequest, protocol: str, tokenizer: str | None
    ) -> TokenEstimate:
        with measure("token_estimation_ms"):
            parts = (
                *(block.text for msg in request.messages for block in msg.blocks),
                *request.stop_sequences,
            )
            content_bytes = sum(len(part.encode("utf-8")) for part in parts)
            overhead = (
                12
                + len(request.model.encode("utf-8"))
                + _FRAMING.get(protocol, 12) * len(request.messages)
                + 4 * len(parts)
                + 8 * len(request.stop_sequences)
                + 4
                * sum(
                    signal is not None
                    for signal in (
                        request.max_output_tokens,
                        request.temperature,
                        request.top_p,
                        request.response_format,
                        request.extensions.openai_reasoning_effort,
                        request.extensions.anthropic_cache,
                        request.extensions.gemini_thinking_budget,
                    )
                )
            )
            count = self._tokenizers.get(tokenizer) if tokenizer is not None else None
            if count is None:
                content_tokens = max(1, (content_bytes + 3) // 4)
                method = "utf8_bytes_per_four"
            else:
                try:
                    content_tokens = sum(count(part) for part in parts)
                    method = "configured_local_tokenizer"
                except (ValueError, RuntimeError):
                    content_tokens = max(1, (content_bytes + 3) // 4)
                    method = "utf8_bytes_per_four"
            return TokenEstimate(
                content_tokens,
                overhead,
                method,
                False,
                max(content_bytes, content_tokens) + overhead,
            )


class OutputTokenEstimator:
    def estimate(
        self, request: InferenceRequest, input_tokens: int, limit: int, default: int
    ) -> int:
        prompt = next(
            (
                msg.content.lower()
                for msg in reversed(request.messages)
                if msg.role == "user"
            ),
            "",
        )
        if match := _EXPLICIT_LENGTH.search(prompt):
            units, unit = int(match[1]), match[2]
            estimate = (
                units
                if unit.startswith("token")
                else (units * 4 + 2) // 3
                if unit.startswith("word")
                else units * 24
            )
        elif any(term in prompt for term in ("classify", "yes or no", "single label")):
            estimate = 12
        elif "extract" in prompt:
            estimate = max(32, input_tokens // 8)
        elif any(term in prompt for term in ("summarize", "summarise", "summary")):
            estimate = max(40, input_tokens // 5)
        elif "translate" in prompt:
            estimate = max(24, input_tokens)
        else:
            estimate = default
        return max(1, min(limit, estimate))
