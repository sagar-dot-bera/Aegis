"""Ordinal routing policy and bounded selection of classifier-only input."""

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from aegis.domain.contracts import InferenceRequest

InputStrategy = Literal[
    "full_conversation", "latest_user", "latest_user_with_context", "head_tail"
]
Region = Literal["easy", "moderate", "hard"]

_REFERENCE = re.compile(
    r"\b(?:above|previous|earlier|preceding|attached|following|continue|again|"
    r"context|documents?|passages?|sources?|(?:the )?(?:first|second|last)"
    r" (?:equation|example|response|answer)|(?:this|that|these|those)\b|it\b)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class ClassificationInput:
    text: str
    omitted: bool = False


@dataclass(frozen=True, slots=True)
class ClassificationInputSelector:
    strategy: InputStrategy = "full_conversation"
    context_messages: int = 4

    def select(self, request: InferenceRequest) -> ClassificationInput:
        messages = request.messages
        indexes: Sequence[int]
        latest = next(
            (i for i in reversed(range(len(messages))) if messages[i].role == "user"),
            None,
        )
        if self.strategy in {"full_conversation", "head_tail"} or latest is None:
            indexes = range(len(messages))
        elif self.strategy == "latest_user":
            indexes = (latest,)
        else:
            dependent = (
                _REFERENCE.search(messages[latest].content) is not None
                # Do not infer independence from an English-only heuristic.
                or not messages[latest].content.isascii()
            )
            start = max(0, latest - self.context_messages) if dependent else latest
            indexes = [
                i
                for i, msg in enumerate(messages)
                if msg.role == "system" or start <= i <= latest
            ]
        return ClassificationInput(
            "\n".join(f"[{messages[i].role}]\n{messages[i].content}" for i in indexes),
            len(indexes) != len(messages),
        )


@dataclass(frozen=True, slots=True)
class ClassificationBudget:
    tokens: int = 2048
    truncation: Literal["abstain", "head_tail"] = "abstain"
    head_ratio: float = 0.25
    trust_truncated: bool = False

    def __post_init__(self) -> None:
        if not 4 <= self.tokens <= 2048 or not 0 < self.head_ratio < 1:
            raise ValueError("Invalid classification token budget")


@dataclass(frozen=True, slots=True)
class ThresholdPolicy:
    low: float = 0.30
    high: float = 0.65
    moderate: Literal["capable", "efficient", "uncertainty", "switchyard"] = "capable"
    uncertainty: Literal["diagnostic", "guard"] = "diagnostic"
    moderate_efficient_ceiling: float = 0.40
    hard_probability_ceiling: float = 0.20
    min_margin: float = 0.10
    max_entropy: float = 0.85

    def __post_init__(self) -> None:
        if not 0 <= self.low < self.high <= 1 or not all(
            0 <= value <= 1
            for value in (
                self.moderate_efficient_ceiling,
                self.hard_probability_ceiling,
                self.min_margin,
                self.max_entropy,
            )
        ):
            raise ValueError("Invalid difficulty thresholds")

    def region(self, score: float) -> Region:
        if not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError("Invalid difficulty score")
        if score < self.low:
            return "easy"
        return "moderate" if score < self.high else "hard"
