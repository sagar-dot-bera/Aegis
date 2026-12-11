"""Provider-neutral types. No provider SDKs belong in this module."""

from dataclasses import dataclass
from enum import StrEnum


class PrivacyAction(StrEnum):
    ALLOW = "allow"
    REDACT = "redact"
    TOKENIZE = "tokenize"
    LOCAL_ONLY = "local_only"
    BLOCK = "block"


@dataclass(frozen=True, slots=True)
class RequestContext:
    request_id: str
    application_id: str
    user_id: str | None = None
    session_id: str | None = None


@dataclass(frozen=True, slots=True)
class Message:
    role: str
    content: str


@dataclass(frozen=True, slots=True)
class InferenceRequest:
    model: str
    messages: tuple[Message, ...]
    stream: bool = False
    max_output_tokens: int | None = None
    temperature: float | None = None


@dataclass(frozen=True, slots=True)
class PreparedInferenceRequest:
    """Internal request payload after local privacy preparation."""

    request: InferenceRequest
    context: RequestContext
    policy_fingerprint: str
    allowed_destinations: frozenset[str]
    signature: bytes


@dataclass(frozen=True, slots=True)
class EntitySpan:
    start: int
    end: int
    entity_type: str
    confidence: float
    categories: frozenset[str] = frozenset()


@dataclass(frozen=True, slots=True)
class DestinationConstraints:
    allowed_destinations: frozenset[str]


@dataclass(frozen=True, slots=True)
class PolicyDecision:
    action: PrivacyAction
    destinations: DestinationConstraints


@dataclass(frozen=True, slots=True)
class ModelCapabilities:
    streaming: bool = False
    tools: bool = False


@dataclass(frozen=True, slots=True)
class ModelMetadata:
    alias: str
    provider: str
    capabilities: ModelCapabilities


@dataclass(frozen=True, slots=True)
class Usage:
    input_tokens: int | None = None
    output_tokens: int | None = None
    reasoning_tokens: int | None = None
    cached_input_tokens: int | None = None
    total_tokens: int | None = None

    @property
    def complete(self) -> bool:
        return self.input_tokens is not None and self.output_tokens is not None


@dataclass(frozen=True, slots=True)
class InferenceResponse:
    model: str
    content: str
    usage: Usage | None = None
    finish_reason: str = "stop"


@dataclass(frozen=True, slots=True)
class StreamEvent:
    kind: str
    content: str = ""
    usage: Usage | None = None
    finish_reason: str = "stop"


@dataclass(frozen=True, slots=True)
class GatewayError:
    code: str
    message: str
